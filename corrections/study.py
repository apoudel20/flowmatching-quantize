#!/usr/bin/env python3
"""Paired correction study on a pretrained CIFAR-10 flow-matching checkpoint. See corrections/README.md.

    python3 -m corrections.study init     --out RUN --checkpoint CKPT --real REAL_PNG_DIR --steps K [...]
    python3 -m corrections.study pilot    --out RUN        FP and Q quality at several step counts (choose K0)
    python3 -m corrections.study quantize --out RUN        simulated W4A8 model + layer manifest
    python3 -m corrections.study fit      --out RUN --fit i        Q-final, Q-step, Q-traj on calibration bank i
    python3 -m corrections.study generate --out RUN --bank b       all conditions on evaluation bank b (uses fit b)
    python3 -m corrections.study latency  --out RUN        paired sampler-latency overhead of the corrections
    python3 -m corrections.study evaluate --out RUN        metrics, paired intervals, tables

Noise banks are disjoint by seed: quantizer calibration from config (500 for stand-in), fit calibration 1000 + i, validation 2000,
evaluation 3000 + b, pilot 4000. Stages skip work that is already on disk; the configuration is frozen by init.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch

from . import affine, fitting, sampling
from .standins import evaluation as ev, fake_quant, torchcfm_cifar as tc

MAIN = ('FP', 'Q', 'Q-final', 'Q-step', 'Q-traj')
EXTRA = ('Q-step-debias', 'Q-traj-warm')
FILES = {'Q-final': 'final', 'Q-step': 'step', 'Q-traj': 'traj', 'Q-step-debias': 'step_debias', 'Q-traj-warm': 'traj_warm'}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize()


def init(args):
    config = {'checkpoint': str(Path(args.checkpoint).resolve()), 'checkpoint_sha256': sha256(args.checkpoint),
              'real': str(Path(args.real).resolve()), 'steps': args.steps, 'weight_bits': args.weight_bits,
              'act_bits': args.act_bits, 'weight_clip': args.weight_clip, 'bins': args.bins, 'calibration': args.calibration,
              'validation': args.validation, 'evaluation': args.evaluation, 'batch': args.batch,
              'fit_batch': args.fit_batch, 'traj_updates': args.traj_updates, 'traj_lr': args.traj_lr,
              'quantizer_calibration': args.quantizer_calibration, 'pilot_steps': args.pilot_steps,
              'pilot_samples': args.pilot_samples, 'bootstrap': args.bootstrap,
              'traj_screen': args.traj_screen, 'traj_warm': not args.no_traj_warm}
    if args.quantizer == 'team':          # keys only added for the team quantizer, so stand-in configs are unchanged
        from quantization import QuantConfig
        if not args.quant_config:
            raise ValueError('--quantizer team needs --quant-config <json>')
        quant = QuantConfig.from_json(Path(args.quant_config))
        config.update(quantizer='team', quant_config=quant.to_json(), weight_bits=quant.weight_bits,
                      act_bits=quant.act_bits, weight_clip=quant.weight_clip)
    path = args.out / 'config.json'
    if path.exists() and read(path) != config:
        raise ValueError(f'{path} differs from the requested configuration; use a new --out')
    write(path, config)
    print(json.dumps(config, indent=2))


class Study:
    def __init__(self, args):
        self.out, self.device = args.out, args.device
        self.cfg = read(self.out / 'config.json')
        if sha256(self.cfg['checkpoint']) != self.cfg['checkpoint_sha256']:
            raise ValueError('Checkpoint changed since init')
        self.fp = tc.load_unet(self.cfg['checkpoint'], self.device)
        self.v_fp = tc.velocity(self.fp)
        self.q = self.v_q = None

    def quantized(self, steps=None, save=True):
        """The simulated quantized model at the study step count (cached clipping ranges) or, for the pilot, at
        another step count (calibrated on the fly, not saved)."""
        cfg = self.cfg
        if cfg.get('quantizer', 'standin') == 'team':
            return self._team_quantized(steps, save)
        q = fake_quant.quantize(self.fp, cfg['weight_bits'], cfg['act_bits'], cfg['weight_clip'])
        v_q = tc.velocity(q)
        path = self.out / 'quantized.pt'
        if steps is None and path.exists():
            clips = torch.load(path, weights_only=True)['clip']
            for layer, clip in zip(fake_quant.quantized_layers(q), clips):
                layer.clip.fill_(float(clip))
        else:
            noise = sampling.noise_bank(cfg['quantizer_calibration'], tc.SHAPE, 500)
            started = time.perf_counter()
            report = fake_quant.calibrate(q, v_q, noise, steps or cfg['steps'], cfg['batch'], self.device)
            if steps is None and save:
                torch.save({'clip': [float(l.clip) for l in fake_quant.quantized_layers(q)]}, path)
                report.update(calibration_noises=len(noise), calibration_seconds=time.perf_counter() - started,
                              weight_bits=cfg['weight_bits'], act_bits=cfg['act_bits'],
                              weight_clip=cfg['weight_clip'], steps=cfg['steps'])
                write(self.out / 'quantizer_manifest.json', report)
        if steps is None:
            self.q, self.v_q = q, v_q
        return q, v_q

    def _team_quantized(self, steps, save):
        """The team quantizer (quantization/): built once at the study step count and stored as a packed file,
        or, for the pilot, calibrated at another step count on the fly and not saved."""
        import quantization
        path = self.out / 'quantized.qfm'
        if steps is None and path.exists():
            q = quantization.load(self.fp, path, self.device)
        else:
            qcfg = quantization.QuantConfig.from_json(self.cfg['quant_config'])
            qcfg.calib_steps = steps or self.cfg['steps']
            started = time.perf_counter()
            q = quantization.build(self.fp, qcfg, self.device, self.cfg['batch'], log=lambda *_: None)
            if steps is None and save:
                info = q.save(path)
                report = q.manifest()
                report.update(calibration_seconds=time.perf_counter() - started, packed_file_bytes=info['measured_bytes'],
                              steps=self.cfg['steps'], build_seconds=q.report['seconds'])
                write(self.out / 'quantizer_manifest.json', report)
        if steps is None:
            self.q, self.v_q = q, q.velocity
        return q, q.velocity

    def corrections(self, fit):
        out = {}
        for name, stem in FILES.items():
            path = self.out / 'fits' / f'fit{fit}' / f'{stem}.pt'
            if path.exists():
                out[name] = affine.load(path).to(self.device)
        return out

    def sample(self, velocity, noise, correction=None, final=None, steps=None):
        return sampling.sample(velocity, noise, steps or self.cfg['steps'], self.cfg['batch'], self.device, correction, final)


def quality(folder, real, device, model=None):
    fake = ev.folder_features(folder, device, model=model)
    return fake, {'KID_x1000': 1000 * ev.kid_score(fake, real), 'FID': ev.fid_score(fake, real),
                  'coverage': ev.coverage(fake, real, device=device)}


def real_features(study):
    path = study.out / 'real_features.npy'
    import numpy as np
    if not path.exists():
        np.save(path, ev.folder_features(study.cfg['real'], study.device))
    return np.load(path)


def pilot(args):
    study = Study(args)
    cfg, real, rows = study.cfg, real_features(study), []
    noise = sampling.noise_bank(cfg['pilot_samples'], tc.SHAPE, 4000)
    for steps in cfg['pilot_steps']:
        _, v_q = study.quantized(steps)
        row = {'steps': steps}
        features = {}
        for name, velocity in (('FP', study.v_fp), ('Q', v_q)):
            sync(study.device)
            started = time.perf_counter()
            x = study.sample(velocity, noise, steps=steps)
            sync(study.device)
            seconds = time.perf_counter() - started
            folder = study.out / 'pilot' / f'{name}_{steps}'
            ev.save_pngs(tc.to_uint8(x), folder)
            features[name], row[name] = quality(folder, real, study.device)
            row[name]['seconds_per_image'] = seconds / len(noise)
            if name == 'FP':
                reference = x
            else:
                row['endpoint_mse'] = float(((x - reference) ** 2).mean())
        row['Q_KID_FP_x1000'] = 1000 * ev.PairedMMD(features['Q'], features['FP'], study.device).value()
        rows.append(row)
        print(json.dumps(row), flush=True)
        write(study.out / 'pilot.json', {'samples': len(noise), 'rows': rows})


def quantize(args):
    study = Study(args)
    study.quantized()
    report = read(study.out / 'quantizer_manifest.json')
    print(json.dumps({k: v for k, v in report.items() if k != 'layers'}, indent=2))


def fit(args):
    study = Study(args)
    cfg, device, steps = study.cfg, study.device, study.cfg['steps']
    study.quantized()
    out = study.out / 'fits' / f'fit{args.fit}'
    if (out / 'fit_log.json').exists():
        print('Fit already complete.')
        return
    calibration = sampling.noise_bank(cfg['calibration'], tc.SHAPE, 1000 + args.fit)
    validation = sampling.noise_bank(cfg['validation'], tc.SHAPE, 2000)
    cost = {}

    def timed(name, function):
        sync(device)
        started = time.perf_counter()
        value = function()
        sync(device)
        cost[name] = time.perf_counter() - started
        return value

    x_fp = timed('teacher_endpoints', lambda: study.sample(study.v_fp, calibration))
    x_q = timed('quantized_endpoints', lambda: study.sample(study.v_q, calibration))
    x_fp_val = study.sample(study.v_fp, validation)
    stats = timed('paired_velocities', lambda: fitting.collect_step_statistics(
        study.v_fp, study.v_q, calibration, steps, cfg['batch'], device, 'quantized'))
    fits, logs = {}, {}
    fits['final'], logs['final'] = fitting.fit_final(x_q, x_fp)
    fits['step'], logs['step'] = fitting.fit_step(stats, cfg['bins'], 'least_squares')
    fits['step_debias'], logs['step_debias'] = fitting.fit_step(stats, cfg['bins'], 'debias')
    screen = (validation[:cfg['traj_screen']], x_fp_val[:cfg['traj_screen']])
    common = dict(steps=steps, bins=cfg['bins'], updates=cfg['traj_updates'], batch=cfg['fit_batch'], lr=cfg['traj_lr'],
                  validation=screen, evaluate_every=max(1, cfg['traj_updates'] // 10), seed=args.fit, device=device)
    fits['traj'], logs['traj'] = fitting.fit_traj(study.v_q, calibration, x_fp, **common)
    if cfg['traj_warm']:      # optional variant: start the trajectory fit from the per-step fit
        fits['traj_warm'], logs['traj_warm'] = fitting.fit_traj(study.v_q, calibration, x_fp, init=fits['step'], **common)
    calls = cfg['calibration'] * steps
    shared = {'final': ('teacher_endpoints', 'quantized_endpoints'), 'step': ('paired_velocities',),
              'step_debias': ('paired_velocities',), 'traj': ('teacher_endpoints',), 'traj_warm': ('teacher_endpoints', 'paired_velocities')}
    model_calls = {'final': {'teacher': calls, 'quantized': calls}, 'step': {'teacher': calls, 'quantized': calls},
                   'step_debias': {'teacher': calls, 'quantized': calls}}
    errors = {'Q': fitting.endpoint_error(study.v_q, validation, x_fp_val, steps, cfg['batch'], device)}
    for name, correction in fits.items():
        correction = correction.to(device)
        kwargs = {'final': correction} if name == 'final' else {'correction': correction}
        errors[name] = fitting.endpoint_error(study.v_q, validation, x_fp_val, steps, cfg['batch'], device, **kwargs)
        seconds = logs[name]['fit_seconds'] + sum(cost[k] for k in shared[name])
        logs[name].update(validation_endpoint_mse=errors[name], calibration_seconds=seconds,
                          calibration_gpu_hours=seconds / 3600,
                          model_calls=model_calls.get(name, {'teacher': calls, 'quantized_forward': logs[name].get('quantized_forward_calls'),
                                                             'quantized_backward': logs[name].get('quantized_backward_calls')}))
        affine.save(correction, out / f'{name}.pt', {k: v for k, v in logs[name].items() if k != 'history'})
    write(out / 'fit_log.json', {'fit': args.fit, 'calibration_seed': 1000 + args.fit, 'validation_seed': 2000,
                                 'shared_seconds': cost, 'validation_endpoint_mse': errors, 'logs': logs,
                                 'device': torch.cuda.get_device_name(0) if torch.device(device).type == 'cuda' else device})
    print(json.dumps({'validation_endpoint_mse': errors,
                      'calibration_seconds': {k: v['calibration_seconds'] for k, v in logs.items()}}, indent=2))


def generate(args):
    study = Study(args)
    cfg, device = study.cfg, study.device
    study.quantized()
    out = study.out / 'samples' / f'bank{args.bank}'
    if (out / 'generate.json').exists():
        print('Bank already generated.')
        return
    corrections = study.corrections(args.bank)
    missing = [name for name in MAIN[2:] if name not in corrections]
    if missing:
        raise ValueError(f'Run fit --fit {args.bank} first; missing {missing}')
    noise = sampling.noise_bank(cfg['evaluation'], tc.SHAPE, 3000 + args.bank)
    report, reference = {}, None
    for name in MAIN + EXTRA:
        if name not in ('FP', 'Q') and name not in corrections:
            continue
        velocity = study.v_fp if name == 'FP' else study.v_q
        kwargs = {} if name in ('FP', 'Q') else {'final' if name == 'Q-final' else 'correction': corrections[name]}
        chunks, seconds = [], []
        with torch.no_grad():
            for i in range(0, len(noise), cfg['batch']):
                x0 = noise[i:i + cfg['batch']].to(device)
                sync(device)
                started = time.perf_counter()
                x = sampling.euler(velocity, x0, cfg['steps'], **kwargs)
                sync(device)
                seconds.append((time.perf_counter() - started) / len(x0))
                chunks.append(x.cpu())
        x = torch.cat(chunks)
        if not torch.isfinite(x).all():
            raise RuntimeError(f'Non-finite samples in {name}')
        reference = x if name == 'FP' else reference
        ev.save_pngs(tc.to_uint8(x), out / name)
        report[name] = {'endpoint_mse': float(((x - reference) ** 2).mean()),
                        'clipped_fraction': float((x.abs() > 1).float().mean()),
                        'sampler_seconds_per_image_median': statistics.median(seconds[1:] or seconds)}
        print(name, json.dumps(report[name]), flush=True)
    write(out / 'generate.json', {'bank': args.bank, 'fit': args.bank, 'noise_seed': 3000 + args.bank,
                                  'samples': len(noise), 'batch': cfg['batch'], 'conditions': report})


def latency(args):
    """Paired timing: Q and each corrected sampler alternate on the same noise; overhead = median paired ratio."""
    study = Study(args)
    cfg, device = study.cfg, study.device
    study.quantized()
    corrections = study.corrections(0)
    result = {}
    for batch in (1, cfg['batch']):
        x0 = sampling.noise_bank(batch, tc.SHAPE, 4500).to(device)
        arms = {'Q': {}, 'Q-final': {'final': corrections['Q-final']}, 'Q-step': {'correction': corrections['Q-step']}}

        def run(kwargs):
            sync(device)
            started = time.perf_counter()
            with torch.no_grad():
                sampling.euler(study.v_q, x0, cfg['steps'], **kwargs)
            sync(device)
            return time.perf_counter() - started

        for kwargs in arms.values():
            run(kwargs)                                     # warm-up
        times = {name: [] for name in arms}
        names = list(arms)
        for r in range(args.repeats):
            for name in names[r % 3:] + names[:r % 3]:      # rotate the order so drift favours no arm
                times[name].append(run(arms[name]))
        result[f'batch_{batch}'] = {
            name: {'median_seconds': statistics.median(times[name]),
                   'overhead_percent_vs_Q': 100 * (statistics.median(a / b for a, b in zip(times[name], times['Q'])) - 1)}
            for name in names}
    result['note'] = 'Q-traj uses the same operations as Q-step (same parameterization), so its overhead is that of Q-step.'
    result['device'] = torch.cuda.get_device_name(0) if torch.device(device).type == 'cuda' else device
    write(study.out / 'latency.json', result)
    print(json.dumps(result, indent=2))


def batched(estimator, counts):
    return estimator.values(torch.stack(counts))


def evaluate(args):
    import numpy as np
    from cleanfid import fid
    study = Study(args)
    cfg, device = study.cfg, study.device
    real = real_features(study)
    model = fid.build_feature_extractor('clean', torch.device(device), use_dataparallel=False)
    banks = sorted(int(p.parent.name[4:]) for p in (study.out / 'samples').glob('bank*/generate.json'))
    per_bank = {}
    for b in banks:
        base = study.out / 'samples' / f'bank{b}'
        generated = read(base / 'generate.json')
        conditions = generated['conditions']
        if (base / 'variants.json').exists():
            conditions.update(read(base / 'variants.json'))
        names = ['FP', *(name for name in conditions if name != 'FP')]
        counts = ev.bootstrap_counts(generated['samples'], cfg['bootstrap'], 100 + b, device)
        features, rows, real_boot, fp_boot = {}, {}, {}, {}
        for name in names:
            cache = base / f'{name}.features.npy'
            if not cache.exists():
                np.save(cache, ev.folder_features(base / name, device, model=model))
            features[name] = np.load(cache)
            if len(features[name]) != generated['samples']:
                raise ValueError(f"Wrong feature count in {cache}. Check the generated PNGs and cached features.")
            rows[name] = {'KID_x1000': 1000 * ev.kid_score(features[name], real), 'FID': ev.fid_score(features[name], real),
                          'coverage': ev.coverage(features[name], real, device=device), **conditions[name]}
            estimator = ev.RealMMD(features[name], real, device)
            rows[name]['KID_unbiased_x1000'] = 1000 * estimator.value()
            real_boot[name] = batched(estimator, counts)
            rows[name]['KID_unbiased_x1000_interval'] = [1000 * v for v in ev.interval(real_boot[name])]
            del estimator
            if name != 'FP':
                estimator = ev.PairedMMD(features[name], features['FP'], device)
                rows[name]['KID_FP_x1000'] = 1000 * estimator.value()
                fp_boot[name] = batched(estimator, counts)
                rows[name]['KID_FP_x1000_interval'] = [1000 * v for v in ev.interval(fp_boot[name])]
                del estimator
        damage = [q - f for q, f in zip(real_boot['Q'], real_boot['FP'])]
        rows['Q']['damage_KID_x1000'] = rows['Q']['KID_unbiased_x1000'] - rows['FP']['KID_unbiased_x1000']
        rows['Q']['damage_KID_x1000_interval'] = [1000 * v for v in ev.interval(damage)]
        resolved = ev.interval(damage)[0] > 0
        for name in names:
            if name in ('FP', 'Q'):
                continue
            row = rows[name]
            delta = [c - q for c, q in zip(real_boot[name], real_boot['Q'])]
            row['delta_KID_x1000_vs_Q'] = row['KID_unbiased_x1000'] - rows['Q']['KID_unbiased_x1000']
            row['delta_KID_x1000_vs_Q_interval'] = [1000 * v for v in ev.interval(delta)]
            delta_fp = [c - q for c, q in zip(fp_boot[name], fp_boot['Q'])]
            row['delta_KID_FP_x1000_vs_Q'] = row['KID_FP_x1000'] - rows['Q']['KID_FP_x1000']
            row['delta_KID_FP_x1000_vs_Q_interval'] = [1000 * v for v in ev.interval(delta_fp)]
            if resolved:      # the ratio is only interpreted when the quantization damage itself is resolved
                row['recovery'] = (rows['Q']['KID_unbiased_x1000'] - row['KID_unbiased_x1000']) / \
                                  (rows['Q']['KID_unbiased_x1000'] - rows['FP']['KID_unbiased_x1000'])
                row['recovery_interval'] = ev.interval([(q - c) / d for q, c, d in zip(real_boot['Q'], real_boot[name], damage) if d > 0])
            else:
                row['recovery'] = None
        for name, baseline in [('Q-step-debias', 'Q-step'), ('traj_mse_from_debias', 'Q-step-debias'),
                               ('traj_spec_w002_cold', 'Q-traj'), ('traj_spec_w010_cold', 'Q-traj'),
                               ('skip3_tbins4+band_debias', 'FP')]:
            if name in rows and baseline in rows:
                delta = [1000 * (a - b0) for a, b0 in zip(real_boot[name], real_boot[baseline])]
                rows[name]['paired_contrast'] = {
                    'against': baseline, 'interval': ev.interval(delta),
                    'delta_KID_x1000': rows[name]['KID_unbiased_x1000'] - rows[baseline]['KID_unbiased_x1000']}
        per_bank[b] = rows
        write(study.out / 'results.json', {'config': cfg, 'banks': per_bank})
        print(f'bank {b} evaluated', flush=True)
    fits = {b: read(study.out / 'fits' / f'fit{b}' / 'fit_log.json') for b in banks}
    latency_report = read(study.out / 'latency.json') if (study.out / 'latency.json').exists() else None
    summary = summarize(per_bank, fits, latency_report, study)
    write(study.out / 'results.json', {'config': cfg, 'banks': per_bank, 'summary': summary, 'latency': latency_report,
                                       'interval': '95% percentile bootstrap over noise ids, paired across conditions',
                                       'spread': 'mean and standard deviation over evaluation banks; each bank uses its own fit'})
    text = table(summary, cfg, len(banks))
    (study.out / 'results.md').write_text(text, encoding='utf-8')     # the table has non-ASCII characters
    print(text)


def summarize(per_bank, fits, latency_report, study):
    summary = {}
    banks = sorted(per_bank)
    for name in dict.fromkeys((*MAIN, *EXTRA, *per_bank[banks[0]])):
        if not all(name in per_bank[b] for b in banks):
            continue
        row = {}
        for key in ('KID_unbiased_x1000', 'KID_x1000', 'FID', 'coverage', 'endpoint_mse', 'KID_FP_x1000', 'delta_KID_x1000_vs_Q',
                    'delta_KID_FP_x1000_vs_Q', 'recovery', 'sampler_seconds_per_image_median'):
            values = [per_bank[b][name].get(key) for b in banks]
            if all(v is not None for v in values):
                row[key] = {'mean': statistics.mean(values), 'sd': statistics.stdev(values) if len(values) > 1 else None,
                            'banks': values}
        if name in FILES:
            stem = FILES[name]
            row['correction_bytes'] = read(study.out / 'fits' / f'fit{banks[0]}' / f'{stem}.pt.json')['tensor_bytes_fp32']
            row['calibration_gpu_hours'] = statistics.mean(fits[b]['logs'][stem]['calibration_gpu_hours'] for b in banks)
            if latency_report:
                arm = 'Q-final' if name == 'Q-final' else 'Q-step'
                row['latency_overhead_percent'] = {k: v[arm]['overhead_percent_vs_Q'] for k, v in latency_report.items()
                                                   if k.startswith('batch_')}
        elif 'model_bytes_delta' in per_bank[banks[0]][name]:
            first = per_bank[banks[0]][name]
            row['correction_bytes'] = first['correction_bytes'] + first['model_bytes_delta']
        summary[name] = row
    return summary


def table(summary, cfg, banks):
    def cell(row, key, digits=3):
        value = row.get(key)
        if value is None:
            return '-'
        if isinstance(value, dict) and 'mean' in value:
            return f"{value['mean']:.{digits}f}" + (f" ± {value['sd']:.{digits}f}" if value['sd'] is not None else '')
        if isinstance(value, dict):
            return ', '.join(f'{k[6:]}: {v:+.2f}%' for k, v in value.items())
        return f'{value:.{digits}g}' if isinstance(value, float) else str(value)
    columns = [('KID×1000', 'KID_unbiased_x1000', 3), ('FID', 'FID', 2), ('coverage', 'coverage', 3),
               ('KID to FP ×1000', 'KID_FP_x1000', 3), ('end-point MSE', 'endpoint_mse', 5), ('recovery', 'recovery', 2),
               ('bytes', 'correction_bytes', 0), ('fit GPU-h', 'calibration_gpu_hours', 3),
               ('latency overhead by batch', 'latency_overhead_percent', 0)]
    text = '| condition | ' + ' | '.join(c[0] for c in columns) + ' |\n|---|' + '---|' * len(columns) + '\n'
    for name, row in summary.items():
        text += f'| {name} | ' + ' | '.join(cell(row, key, digits) for _, key, digits in columns) + ' |\n'
    text += (f"\nCIFAR-10, Euler {cfg['steps']} steps, simulated W{cfg['weight_bits']}A{cfg['act_bits']}, "
             f"{cfg['evaluation']} images per condition and bank, {banks} bank(s). Values show the mean ± standard deviation over banks. "
             'KID, FID and coverage are against the CIFAR-10 test images. "KID to FP" is against the full-precision samples '
             'from the same noise. Recovery = (KID_Q − KID) / (KID_Q − KID_FP), shown only when the quantization damage is '
             'resolved by the paired bootstrap.\n')
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['init', 'pilot', 'quantize', 'fit', 'generate', 'latency', 'evaluate'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--fit', type=int, default=0)
    parser.add_argument('--bank', type=int, default=0)
    parser.add_argument('--repeats', type=int, default=30, help='latency only')
    group = parser.add_argument_group('init only')
    group.add_argument('--checkpoint')
    group.add_argument('--real', help='folder of the 10,000 CIFAR-10 test PNGs (benchmark.py prepare exports one)')
    group.add_argument('--steps', type=int, help='Euler steps K0')
    group.add_argument('--weight-bits', type=int, default=4)
    group.add_argument('--act-bits', type=int, default=8)
    group.add_argument('--weight-clip', choices=['max', 'mse'], default='mse')
    group.add_argument('--quantizer', choices=['standin', 'team'], default='standin')
    group.add_argument('--quant-config', help='QuantConfig JSON for --quantizer team (see quantization/README.md)')
    group.add_argument('--bins', type=int, default=4)
    group.add_argument('--calibration', type=int, default=1024)
    group.add_argument('--validation', type=int, default=2048)
    group.add_argument('--evaluation', type=int, default=10000)
    group.add_argument('--batch', type=int, default=500)
    group.add_argument('--fit-batch', type=int, default=64)
    group.add_argument('--traj-updates', type=int, default=300)
    group.add_argument('--traj-lr', type=float, default=1e-2)
    group.add_argument('--quantizer-calibration', type=int, default=256)
    group.add_argument('--pilot-steps', type=int, nargs='+', default=[10, 20, 50, 100])
    group.add_argument('--pilot-samples', type=int, default=2000)
    group.add_argument('--bootstrap', type=int, default=500)
    group.add_argument('--traj-screen', type=int, default=512, help='validation noises used during trajectory fitting')
    group.add_argument('--no-traj-warm', action='store_true', help='skip the Q-traj variant started from Q-step')
    args = parser.parse_args()
    try:
        globals()[args.stage](args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
