#!/usr/bin/env python3
"""Quantization and evaluation commands.

    python -m quantization.cli inventory   --checkpoint CKPT
    python -m quantization.cli compare     --checkpoint CKPT --out DIR --config SPEC [--config SPEC ...] [--kid N]
    python -m quantization.cli build       --checkpoint CKPT --config SPEC --out DIR
    python -m quantization.cli report      --checkpoint CKPT --packed FILE [--corrections PT ...]
    python -m quantization.cli sensitivity --checkpoint CKPT --config SPEC --out DIR
    python -m quantization.cli profile     --checkpoint CKPT --packed FILE --out DIR
    python -m quantization.cli rd          --checkpoint CKPT --config SPEC --out DIR
    python -m quantization.cli sweep       --checkpoint CKPT --config SPEC --bits 3 4 5 6 8 --out DIR --kid N

SPEC is a JSON file, or comma-separated key=value overrides of the QuantConfig defaults
(e.g. "weight_method=rtn,weight_clip=max,act_bits=None"), or "standin:<weight bits>" for the correction study's
stand-in quantizer (per-channel symmetric, MSE clip, A8 symmetric per layer, calibrated on its seed-500 bank),
or "packed:<file>" for a saved packed model (evaluates exactly the frozen artifact).

Noise banks (disjoint from corrections/study.py, which uses 500, 1000+i, 2000, 3000+b, 4000 and 10-13):
    600 quantizer calibration (Hessians and activation ranges)   700 sensitivity
    800 endpoint MSE (development)   801 velocity gain   802 KID / FID (development samples)
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from corrections.standins import evaluation as ev, fake_quant, torchcfm_cifar as tc
from . import accounting, diagnostics as dg, rd as rdmod
from .config import QuantConfig, selected, weight_layers, layer_kind
from .model import build, fp_velocity, hessians, load, noise_bank

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'runs' / 'data'
REAL = DATA / 'real_test_32'
CHECKPOINT = DATA / 'checkpoint.pt'


def parse_spec(spec):
    if spec.startswith('standin:'):
        return 'standin', int(spec.split(':')[1])
    if spec.startswith('packed:'):
        return 'packed', spec.split(':', 1)[1]
    if spec.endswith('.json'):
        return 'team', QuantConfig.from_json(Path(spec))
    values = {}
    for item in filter(None, spec.split(',')):
        key, value = item.split('=', 1)
        try:
            values[key] = json.loads(value)
        except json.JSONDecodeError:
            values[key] = None if value == 'None' else value
    return 'team', QuantConfig(**values)


def spec_name(spec):
    return spec.replace('=', '').replace(',', '_').replace(':', '').replace('/', '_').replace('\\', '_').replace('.json', '')


class Session:
    """Shared state for one command: FP model, FP endpoints per bank, cached Hessians, real features."""

    def __init__(self, args):
        self.args, self.device = args, args.device
        self.fp = tc.load_unet(args.checkpoint, self.device)
        self.v_fp = fp_velocity(self.fp)
        self.cache = {}

    def fp_samples(self, n, seed, steps):
        key = ('fp', n, seed, steps)
        if key not in self.cache:
            self.cache[key] = dg.sample(self.v_fp, noise_bank(n, seed), steps, self.args.batch, self.device)
        return self.cache[key]

    def hessians_for(self, cfg):
        key = ('H', cfg.calib_samples, cfg.calib_seed, cfg.calib_steps)
        if key not in self.cache:
            names = selected(self.fp, QuantConfig(scope='all'))
            self.cache[key] = hessians(self.fp, names, noise_bank(cfg.calib_samples, cfg.calib_seed),
                                       cfg.calib_steps, 32, self.device, log=lambda *_: None)
        return self.cache[key]

    def quantize(self, spec):
        kind, value = parse_spec(spec)
        started = time.perf_counter()
        if kind == 'standin':
            q = fake_quant.quantize(self.fp, value, 8, 'mse')
            v = tc.velocity(q)
            fake_quant.calibrate(q, v, noise_bank(256, 500), self.args.steps, self.args.batch, self.device)
            return None, v, {'build_seconds': time.perf_counter() - started}
        if kind == 'packed':
            model = load(self.fp, value, self.device)
            model.report.update(weights={}, activations={})
            return model, model.velocity, {'build_seconds': time.perf_counter() - started}
        H = self.hessians_for(value) if value.weight_method == 'gptq' and value.weight_bits else None
        model = build(self.fp, value, self.device, self.args.batch, hessian_cache=H, log=lambda *_: None)
        return model, model.velocity, {'build_seconds': time.perf_counter() - started}

    def real_features(self):
        path = Path(self.args.out) / 'real_features_test.npy'
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, ev.folder_features(self.args.real, self.device))
        return np.load(path)

    def quality(self, velocity, n, folder):
        x = dg.sample(velocity, noise_bank(n, 802), self.args.steps, self.args.batch, self.device)
        ev.save_pngs(tc.to_uint8(x), folder)
        f = ev.folder_features(folder, self.device)
        real = self.real_features()
        return x, f, {'KID_x1000': 1000 * ev.kid_score(f, real), 'FID': ev.fid_score(f, real)}


def evaluate_spec(s, spec, out, args):
    model, v, row = s.quantize(spec)
    row = {'spec': spec, **row}
    if model is not None:
        row['label'] = model.cfg.label()
        man = model.manifest()
        row['bits_per_parameter'] = man['totals']['average_bits_per_parameter']
        row['theoretical_bytes'] = man['totals']['theoretical_bytes']
        w = model.report['weights']
        if w:
            row['weight_sqnr_db_mean'] = float(np.mean([r['sqnr_db'] for r in w.values()]))
            rel = [r['output_rel_error'] for r in w.values() if 'output_rel_error' in r]
            if rel:
                row['output_rel_error_mean'] = float(np.mean(rel))
        a = model.report['activations']
        if a:
            row['act_sqnr_db_mean'] = float(np.mean([b['sqnr_db'] for r in a.values() for b in r]))
            row['act_clipped_fraction_max'] = max(b['clipped_fraction'] for r in a.values() for b in r)
        if args.save_models:
            folder = out / 'models' / spec_name(spec)
            info = model.save(folder / 'model.qfm')
            row['packed_file_bytes'] = info['measured_bytes']
            (folder / 'manifest.json').write_text(json.dumps(man, indent=2))
            (folder / 'build_report.json').write_text(json.dumps(model.report, indent=2))
    x_fp = s.fp_samples(args.n_endpoint, 800, args.steps)
    x = dg.sample(v, noise_bank(args.n_endpoint, 800), args.steps, args.batch, args.device)
    row['endpoint_mse'] = dg.endpoint_mse(x, x_fp)
    row['endpoint_mse_fp_var_ratio'] = row['endpoint_mse'] / float(x_fp.var())
    row['nonfinite'] = int((~torch.isfinite(x)).sum())
    if args.gain:
        g = dg.velocity_gain(v, s.v_fp, noise_bank(args.gain, 801), args.steps, args.batch, args.device)
        row['gain'] = g['summary']
        (out / 'gain').mkdir(parents=True, exist_ok=True)
        (out / 'gain' / f'{spec_name(spec)}.json').write_text(json.dumps(g, indent=2))
    if args.kid:
        _, f, q = s.quality(v, args.kid, out / 'samples' / spec_name(spec))
        row.update(q)
        if 'fp_features' not in s.cache:
            _, s.cache['fp_features'], s.cache['fp_quality'] = s.quality(s.v_fp, args.kid, out / 'samples' / 'FP')
        row['KID_vs_FP_samples_x1000'] = 1000 * ev.PairedMMD(f, s.cache['fp_features'], args.device).value()
        row['FP'] = s.cache['fp_quality']
    return row


def compare(args):
    s, out = Session(args), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = out / 'results.jsonl'
    for spec in args.config:
        row = evaluate_spec(s, spec, out, args)
        row.update(steps=args.steps, n_endpoint=args.n_endpoint, kid_samples=args.kid, checkpoint=Path(args.checkpoint).name)
        with open(results, 'a') as f:
            f.write(json.dumps(row) + '\n')
        print(json.dumps({k: v for k, v in row.items() if k not in ('gain', 'FP')} | (
            {'gain_q': [round(x, 3) for x in row['gain']['gain_by_quarter']],
             'fine_band_q': [round(x, 3) for x in row['gain']['finest_band_gain_by_quarter']]} if 'gain' in row else {})), flush=True)
        torch.cuda.empty_cache()


def sweep(args):
    base = args.config[0]
    args.config = [f'{base},weight_bits={b}' if not base.endswith('.json') else base for b in args.bits]
    if base.endswith('.json'):
        cfg = QuantConfig.from_json(Path(base))
        args.config = []
        for b in args.bits:
            path = Path(args.out) / 'configs' / f'w{b}.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            QuantConfig(**{**cfg.to_json(), 'weight_bits': b}).save(path)
            args.config.append(str(path))
    compare(args)


def build_cmd(args):
    s, out = Session(args), Path(args.out)
    kind, cfg = parse_spec(args.config[0])
    model, _, _ = s.quantize(args.config[0])
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / 'config.json')
    info = model.save(out / 'model.qfm')
    (out / 'manifest.json').write_text(json.dumps(model.manifest(), indent=2))
    (out / 'build_report.json').write_text(json.dumps(model.report, indent=2))
    print(json.dumps({'packed': str(out / 'model.qfm'), 'measured_bytes': info['measured_bytes'],
                      'seconds': model.report['seconds']}, indent=2))


def report(args):
    s = Session(args)
    model = load(s.fp, args.packed, args.device)
    table = accounting.storage_table(model, args.packed, args.corrections or ())
    noise = noise_bank(args.batch, 801)
    table['memory FP (measured)'] = accounting.peak_memory(s.v_fp, noise, args.steps, args.device)
    table['memory fake-quant, FP32 weights kept (measured)'] = accounting.peak_memory(model.velocity, noise, args.steps, args.device)
    weights = sum(t.numel() for t in model.packed.values() for t in [t['codes']])
    table['note'] = ('fake quantization keeps decoded FP32 weights on the device, so its measured memory includes '
                     f'{4 * weights} bytes of FP32 copies of quantized weights; a packed deployment would hold the '
                     'theoretical bytes instead (not measured: no low-bit kernels here)')
    print(json.dumps(table, indent=2))
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / 'accounting.json').write_text(json.dumps(table, indent=2))


def sensitivity(args):
    s, out = Session(args), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, _, _ = s.quantize(args.config[0])
    noise = noise_bank(args.n_endpoint, 700)
    x_fp = dg.sample(s.v_fp, noise, args.steps, args.batch, args.device)
    full = dg.endpoint_mse(dg.sample(model.velocity, noise, args.steps, args.batch, args.device), x_fp)
    rows = dg.sensitivity(s.fp, model, noise, args.steps, args.batch, args.device, x_fp, parts=('weight', 'act', 'both'),
                          log=lambda r: print(json.dumps(r), flush=True))
    kinds = {n: layer_kind(n, m) for n, m in weight_layers(s.fp)}
    for r in rows:
        r['kind'] = kinds[r['layer']]
        r['params'] = dict(s.fp.named_modules())[r['layer']].weight.numel()
    (out / 'sensitivity.json').write_text(json.dumps({'spec': args.config[0], 'full_model_endpoint_mse': full,
                                                      'noises': len(noise), 'seed': 700, 'rows': rows}, indent=2))


def profile(args):
    s, out = Session(args), Path(args.out)
    model = load(s.fp, args.packed, args.device)
    prof = dg.act_profile(model, noise_bank(args.n_endpoint, 801), args.steps, args.batch, args.device, bins=args.bins)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'act_profile.json').write_text(json.dumps(prof, indent=2))
    worst = sorted(((max(b['clipped_fraction'] for b in rows), n) for n, rows in prof.items()), reverse=True)[:8]
    print(json.dumps(worst, indent=2))


def rd(args):
    s, out = Session(args), Path(args.out)
    model, _, _ = s.quantize(args.config[0])
    H = s.hessians_for(model.cfg)
    res = rdmod.analyze(s.fp, model, H)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'rd.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res['totals'], indent=2))


def inventory(args):
    from .model import SHAPE
    s = Session(args)
    for n, m in weight_layers(s.fp):
        print(f'{n:45s} {type(m).__name__:7s} {layer_kind(n, m):16s} {tuple(m.weight.shape)}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['inventory', 'compare', 'build', 'report', 'sensitivity', 'profile', 'rd', 'sweep'])
    p.add_argument('--checkpoint', default=str(CHECKPOINT))
    p.add_argument('--real', type=Path, default=REAL, help='CIFAR-10 test images for --kid')
    p.add_argument('--config', action='append', default=[])
    p.add_argument('--out')
    p.add_argument('--packed')
    p.add_argument('--corrections', nargs='*')
    p.add_argument('--device', default='cuda')
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--n-endpoint', type=int, default=512)
    p.add_argument('--gain', type=int, default=0, help='noises for the velocity-gain diagnostic (0 = skip)')
    p.add_argument('--kid', type=int, default=0, help='samples for KID/FID (0 = skip)')
    p.add_argument('--bits', type=int, nargs='+', default=[3, 4, 5, 6, 8])
    p.add_argument('--bins', type=int, default=10)
    p.add_argument('--save-models', action='store_true')
    args = p.parse_args()
    {'build': build_cmd}.get(args.command, globals().get(args.command))(args)


if __name__ == '__main__':
    main()
