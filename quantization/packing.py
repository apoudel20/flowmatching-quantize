"""Packed serialization of a QuantizedUNet, and decoding it back.

File layout: 8-byte magic b'QFMPACK1', 8-byte little-endian header length, UTF-8 JSON header, then the blobs
back to back. Blobs:
    <layer>.codes      weight codes, b bits each, packed little-endian (LSB first) into bytes
    <layer>.scale      FP16 weight scales [O, groups]
    <layer>.zero       weight zero points, b bits each, packed (asymmetric weights only)
    <layer>.act_scale  FP32 activation scale per time bin
    <layer>.act_zero   uint8 activation zero point per time bin (asymmetric activations only)
    every other state-dict tensor of the UNet (biases, norms, FP layers) as raw FP32
The file is self-contained: load() overwrites every parameter of the architecture it is given.
"""
import copy
import json
import math
from pathlib import Path
import struct

import numpy as np
import torch

from . import core
from .config import QuantConfig

MAGIC = b'QFMPACK1'


def pack_bits(codes, bits):
    a = np.ascontiguousarray(codes.reshape(-1).numpy() if torch.is_tensor(codes) else codes, dtype=np.uint8)
    if a.size and int(a.max()) >= 2 ** bits:
        raise ValueError(f'code {int(a.max())} does not fit in {bits} bits')
    planes = (a[:, None] >> np.arange(bits, dtype=np.uint8)) & 1
    return np.packbits(planes.reshape(-1), bitorder='little').tobytes()


def unpack_bits(buf, bits, count):
    planes = np.unpackbits(np.frombuffer(buf, np.uint8), bitorder='little')[:count * bits].reshape(count, bits)
    return (planes.astype(np.uint16) << np.arange(bits, dtype=np.uint16)).sum(1).astype(np.uint8)


def packed_bytes(count, bits):
    return math.ceil(count * bits / 8)


def save(model, path):
    """Write the packed file; returns {'measured_bytes', 'header_bytes', 'blobs': {key: bytes}}."""
    cfg, blobs, entries = model.cfg, [], []

    def add(key, raw, **meta):
        entries.append({'key': key, 'nbytes': len(raw), **meta})
        blobs.append(raw)

    quantized_weights = set()
    for name, layer in model.layers().items():
        if name in model.packed:
            p = model.packed[name]
            add(f'{name}.codes', pack_bits(p['codes'], cfg.weight_bits), kind='bits', bits=cfg.weight_bits,
                shape=list(p['codes'].shape))
            add(f'{name}.scale', p['scale'].numpy().astype('<f2').tobytes(), kind='raw', dtype='float16',
                shape=list(p['scale'].shape))
            if not cfg.weight_symmetric:
                add(f'{name}.zero', pack_bits(p['zero'], cfg.weight_bits), kind='bits', bits=cfg.weight_bits,
                    shape=list(p['zero'].shape))
            quantized_weights.add(f'{name}.weight')
        if layer.act is not None:
            add(f'{name}.act_scale', layer.act.scale.cpu().numpy().astype('<f4').tobytes(), kind='raw',
                dtype='float32', shape=list(layer.act.scale.shape))
            if not layer.act.symmetric:
                if layer.act.bits <= 8:
                    add(f'{name}.act_zero', layer.act.zero.cpu().numpy().astype(np.uint8).tobytes(), kind='raw',
                        dtype='uint8', shape=list(layer.act.zero.shape))
                else:
                    add(f'{name}.act_zero', layer.act.zero.cpu().numpy().astype('<u2').tobytes(), kind='raw',
                        dtype='uint16', shape=list(layer.act.zero.shape))
    for key, tensor in fp_state(model).items():
        if key not in quantized_weights:
            add(key, tensor.detach().cpu().float().numpy().astype('<f4').tobytes(), kind='raw', dtype='float32',
                shape=list(tensor.shape))
    offset = 0
    for e in entries:
        e['offset'], offset = offset, offset + e['nbytes']
    header = json.dumps({'format': 1, 'config': cfg.to_json(), 'names': model.names, 'tensors': entries}).encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        f.write(MAGIC + struct.pack('<Q', len(header)) + header)
        for b in blobs:
            f.write(b)
    return {'measured_bytes': path.stat().st_size, 'header_bytes': len(MAGIC) + 8 + len(header),
            'blobs': {e['key']: e['nbytes'] for e in entries}}


def fp_state(model):
    """State dict of the wrapped UNet under the original (unwrapped) names, quantizer buffers excluded."""
    out = {}
    for key, tensor in model.net.state_dict().items():
        if '.act.' in key or key.endswith(('.act.scale', '.act.zero')):
            continue
        out[key.replace('.inner.', '.')] = tensor
    return out


def read(path):
    data = Path(path).read_bytes()
    if data[:8] != MAGIC:
        raise ValueError('not a packed QFM file')
    (n,) = struct.unpack('<Q', data[8:16])
    header = json.loads(data[16:16 + n])
    base = 16 + n
    blobs = {e['key']: (e, data[base + e['offset']: base + e['offset'] + e['nbytes']]) for e in header['tensors']}
    return header, blobs


def _tensor(entry, raw):
    if entry['kind'] == 'bits':
        count = int(np.prod(entry['shape']))
        return torch.from_numpy(unpack_bits(raw, entry['bits'], count).reshape(entry['shape']).copy())
    dtype = {'float16': '<f2', 'float32': '<f4', 'uint8': np.uint8, 'uint16': '<u2'}[entry['dtype']]
    return torch.from_numpy(np.frombuffer(raw, dtype=dtype).reshape(entry['shape']).copy())


@torch.no_grad()
def load(fp_net, path, device='cuda'):
    """Rebuild the QuantizedUNet from a packed file. fp_net only supplies the architecture: every tensor is
    overwritten from the file."""
    from .model import QuantLayer, QuantizedUNet, _replace
    header, blobs = read(path)
    cfg = QuantConfig.from_json(header['config'])
    names = header['names']
    net = copy.deepcopy(fp_net).to(device).eval().requires_grad_(False)
    state = net.state_dict()
    cmax, fixed = core.code_range(cfg.weight_bits, cfg.weight_symmetric) if cfg.weight_bits else (None, None)
    loaded, packed = set(), {}
    for key in state:
        if key in blobs:
            state[key].copy_(_tensor(*blobs[key]).float())
            loaded.add(key)
    for name in names:
        if f'{name}.codes' not in blobs:
            continue
        codes = _tensor(*blobs[f'{name}.codes'])
        scale = _tensor(*blobs[f'{name}.scale'])
        zero = _tensor(*blobs[f'{name}.zero']) if f'{name}.zero' in blobs else torch.full_like(scale, fixed, dtype=torch.uint8)
        o, k = codes.shape
        g = k // scale.shape[1]
        w = core.decode(codes.float().reshape(o, -1, g), scale.float()[..., None], zero.float()[..., None]).reshape(o, k)
        state[f'{name}.weight'].copy_(w.reshape(state[f'{name}.weight'].shape))
        loaded.add(f'{name}.weight')
        packed[name] = {'codes': codes, 'scale': scale.half(), 'zero': zero}
    missing = set(state) - loaded
    if missing:
        raise ValueError(f'packed file does not cover {sorted(missing)[:5]}...')
    timer = core.Bin(cfg.act_time_bins)
    modules = dict(net.named_modules())
    for name in names:
        act = None
        if f'{name}.act_scale' in blobs:
            la = cfg.layer_act(name)
            act_scale = _tensor(*blobs[f'{name}.act_scale'])
            act = core.ActQuant(la['act_bits'], la['act_symmetric'], act_scale.numel(), timer, cfg.reservoir).to(device)
            act.scale.copy_(act_scale)
            if f'{name}.act_zero' in blobs:
                act.zero.copy_(_tensor(*blobs[f'{name}.act_zero']).float())
            else:
                act.zero.fill_(core.code_range(la['act_bits'], True)[1])
        _replace(net, name, QuantLayer(modules[name], act))
    report = {'config': cfg.to_json(), 'loaded_from': str(path)}
    return QuantizedUNet(net, cfg, names, packed, timer, report).eval()
