"""Layer/precision manifest and storage and memory accounting.

Every number carries one of these labels:
    theoretical  computed from tensor sizes and bit widths (packed codes, FP16 scales, zero points, FP32 rest)
    measured     the size of the packed file on disk, or torch.cuda.max_memory_allocated during sampling
Fake quantization keeps FP32 weights on the device, so its measured memory shows no savings by construction.
"""
import json
import math
from pathlib import Path

import torch

from .config import ALWAYS_FP, layer_kind, weight_layers

FP_REASONS = {
    'stem': 'input stem: fan-in 27 (3x3x3), 3.5k weights; first layer, kept FP as is standard',
    'output': 'output conv writes the velocity directly; kept FP as is standard',
    'attn_qkv': 'attention not in the selected scope',
    'attn_proj_out': 'attention not in the selected scope',
    'time_embed': 'time embedding not in the selected scope',
    'emb_layers': 'ResBlock time-embedding projection not in the selected scope',
}


def _group(cfg, fan_in):
    return fan_in if cfg.group_size is None else min(cfg.group_size, fan_in)


def manifest(model):
    """One row per weight layer of the UNet plus totals. Bits are theoretical."""
    cfg = model.cfg
    original = {n.replace('.inner', ''): m for n, m in model.net.named_modules()
                if isinstance(m, (torch.nn.Conv2d, torch.nn.Conv1d, torch.nn.Linear))}
    layers = model.layers()
    rows, total = [], {'weight_params': 0, 'quantized_weight_params': 0, 'bits': 0}
    for name, m in original.items():
        n, o = m.weight.numel(), m.weight.shape[0]
        fan_in = n // o
        bias = 0 if m.bias is None else m.bias.numel()
        row = {'layer': name, 'kind': layer_kind(name, m), 'type': type(m).__name__, 'shape': list(m.weight.shape),
               'weights': n, 'bias': bias}
        q = name in layers and name in model.packed
        if q:
            g = _group(cfg, fan_in)
            groups = n // g
            scale_bits, zero_bits = 16 * groups, (0 if cfg.weight_symmetric else cfg.weight_bits * groups)
            row.update(weight_bits=cfg.weight_bits, granularity='per-channel' if g == fan_in else f'group {g}',
                       symmetric=cfg.weight_symmetric, method=cfg.weight_method,
                       weight_code_bits=n * cfg.weight_bits, scale_bits=scale_bits, zero_bits=zero_bits,
                       bits_per_weight=(n * cfg.weight_bits + scale_bits + zero_bits) / n)
            weight_bits = n * cfg.weight_bits + scale_bits + zero_bits
            total['quantized_weight_params'] += n
        else:
            row.update(weight_bits=32, reason=FP_REASONS.get(row['kind'], 'kept FP by the keep list')
                       if name not in layers else 'weights FP (weight_bits None)')
            weight_bits = 32 * n
        act = layers[name].act if name in layers else None
        act_bits = 0
        if act is not None:
            zero_elem_bits = 0 if act.symmetric else (8 if act.bits <= 8 else 16)
            act_bits = act.scale.numel() * (32 + zero_elem_bits)
            row.update(act_bits=act.bits, act_symmetric=act.symmetric, act_time_bins=act.scale.numel(),
                       act_param_bits=act_bits)
        else:
            row['act_bits'] = 32
        row['stored_bits'] = weight_bits + 32 * bias + act_bits
        stats = model.report.get('weights', {}).get(name)
        if stats:
            row.update({k: stats[k] for k in stats if k not in ('kind', 'shape')})
        acts = model.report.get('activations', {}).get(name)
        if acts:
            row['act_clipped_fraction_max'] = max(a['clipped_fraction'] for a in acts)
            row['act_sqnr_db_min'] = min(a['sqnr_db'] for a in acts)
        rows.append(row)
        total['weight_params'] += n
        total['bits'] += row['stored_bits']
    other = sum(t.numel() for k, t in model.net.state_dict().items()
                if not k.endswith(('.weight', '.bias', '.act.scale', '.act.zero')) or _is_norm(k, model))
    norm_params = sum(t.numel() for k, t in model.net.state_dict().items() if _is_norm(k, model))
    total['norm_params_fp32'] = norm_params
    total['bits'] += 32 * norm_params
    params = sum(p.numel() for p in model.net.parameters())
    total.update(parameters=params, fp32_bytes=4 * params, theoretical_bytes=math.ceil(total['bits'] / 8),
                 quantized_fraction=total['quantized_weight_params'] / params,
                 average_bits_per_parameter=total['bits'] / params,
                 compression_vs_fp32=4 * params / math.ceil(total['bits'] / 8))
    assert other == norm_params, 'state dict has tensors the manifest does not account for'
    notes = [
        'A8 means the inputs of the quantized weight layers. Attention matmuls, softmax, GroupNorm, SiLU, residual adds '
        'and the time-step sinusoid stay FP32.',
        'Biases and GroupNorm affine parameters stay FP32. Weight scales are FP16; activation scales FP32 per time bin.',
        'Simulated: arithmetic is FP32 on decoded values. Sizes in this manifest are theoretical.',
    ]
    return {'config': cfg.to_json(), 'label': cfg.label(), 'layers': rows, 'totals': total, 'notes': notes}


def _is_norm(key, model):
    modules = dict(model.net.named_modules())
    owner = modules.get(key.rsplit('.', 1)[0])
    return isinstance(owner, torch.nn.GroupNorm)


def storage_table(model, packed_path=None, corrections=()):
    """Totals by category with labels; measured file size if packed_path is given."""
    man = manifest(model)
    rows = man['layers']
    t = man['totals']
    q = [r for r in rows if 'reason' not in r]
    out = {
        'fp32_model_bytes (theoretical)': t['fp32_bytes'],
        'quantized_weight_codes_bytes (theoretical)': sum(r['weight_code_bits'] for r in q) / 8,
        'weight_scales_bytes (theoretical)': sum(r['scale_bits'] for r in q) / 8,
        'weight_zero_points_bytes (theoretical)': sum(r['zero_bits'] for r in q) / 8,
        'activation_ranges_bytes (theoretical)': sum(r.get('act_param_bits', 0) for r in rows) / 8,
        'fp_weight_layers_bytes (theoretical)': sum(4 * r['weights'] for r in rows if 'reason' in r),
        'biases_and_norms_bytes (theoretical)': sum(4 * r['bias'] for r in rows) + 4 * t['norm_params_fp32'],
        'total_bytes (theoretical)': t['theoretical_bytes'],
        'compression_vs_fp32 (theoretical)': t['compression_vs_fp32'],
    }
    if packed_path is not None:
        size = Path(packed_path).stat().st_size
        out['packed_file_bytes (measured)'] = size
        out['packed_file_overhead_over_theoretical_bytes (measured - theoretical)'] = size - t['theoretical_bytes']
        out['compression_vs_fp32 (measured file)'] = t['fp32_bytes'] / size
    total_corr = 0
    for path in corrections:
        info = json.loads(Path(str(path) + '.json').read_text())
        out[f'correction {Path(path).name} tensor bytes fp32 (theoretical)'] = info['tensor_bytes_fp32']
        out[f'correction {Path(path).name} file bytes (measured)'] = info['file_bytes']
        total_corr += info['tensor_bytes_fp32']
    if corrections:
        out['model + corrections tensor bytes (theoretical)'] = t['theoretical_bytes'] + total_corr
    return out


@torch.no_grad()
def peak_memory(velocity, noise, steps, device='cuda'):
    """Measured peak torch allocation while sampling one batch (bytes), and the allocation before sampling."""
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    x = noise.to(device)
    dt = 1.0 / steps
    for k in range(steps):
        x = x + dt * velocity(x, k * dt)
    torch.cuda.synchronize(device)
    return {'allocated_before_bytes (measured)': before,
            'peak_allocated_bytes (measured)': torch.cuda.max_memory_allocated(device),
            'batch': len(noise), 'steps': steps}
