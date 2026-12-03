"""Mechanism screen on a finished study's model: controls, a strength sweep, band-wise and on-policy gain inversion.

    python3 -m corrections.mechanism --study runs/cifar_w5a8 --out runs/mechanism_k50 --bank 10 --arms full
    python3 -m corrections.mechanism --study runs/cifar_w5a8 --out runs/mechanism_k8 --bank 10 --arms sweep --steps 8

--study is a directory made by corrections.study (config.json, real_features.npy, and quantized.pt for the stand-in
quantizer or quantized.qfm for the team quantizer); its checkpoint and quantized model (Study.quantized) are
reused, also at other step counts. Calibration noise uses seed
1000 + bank and evaluation noise seed 3000 + bank, so a bank index that the study did not use gives fresh data.

Arms
    FP, Q                      the two samplers
    ls, debias                 per-(time bin, channel) fits (fitting.fit_step)
    FP+debias                  the debias correction applied to the full-precision model (restoration control)
    band_debias                per-(time bin, channel, frequency band) gain inversion (spectral.fit_band)
    step_debias                debias with one row per sampler step instead of four time bins (tables.fit_table)
    band_step, band_dyadic     band_debias with one row per step, or rows that halve toward the end (tables.time_index)
    <fit>_onpolicy             gains re-measured on the trajectories of the sampler corrected by <fit> (one round)
    <fit>_x<s>                 any fit moved toward or past the identity
    qdrift, step_scale         published per-step rules ported to this sampler (tables.fit_qdrift, fit_step_scale)
    state_step                 band_step with a state term in every non-DC band: the quantized velocity is fitted as
                               A * v_fp + B * x per (step, channel, band) and inverted (state.fit_state); the DC row
                               and the offset are those of band_step
    state_gate                 state_step where the state and the velocity are not nearly collinear
                               (1 - rho^2 >= 0.02), no correction of the band elsewhere
    <state fit>_zero, _two     the state-aware fit with its band rows moved to a closed-loop strength
                               (strength.sweep on the first 256 calibration noises, strengths 0 .. 4): _zero where the
                               band-mean leftover noise of the end states reaches 0, _two at the first of that and
                               "band-mean signal gain reaches 1"; a suffix _n<count> runs the sweep on the first
                               <count> calibration noises instead (state_step_two_n32); the fit may be an
                               on-policy one (state_step_onpolicy_two_n32)

Stages (calibrate, generate, evaluate) skip work that is already in --out. Writes results.json and results.md.
"""
import argparse
import json
import re
import time
import types
from pathlib import Path

import torch

from . import fitting, sampling, spectral, state, strength, study as base, tables
from .affine import TimeBinAffine
from .standins import evaluation as ev, torchcfm_cifar as tc

ARMS = {'full': ('FP', 'Q', 'ls', 'debias', 'debias_x0.5', 'debias_x1.5', 'debias_x2', 'FP+debias', 'band_debias',
                 'debias_onpolicy', 'band_debias_onpolicy'),
        'sweep': ('FP', 'Q', 'ls', 'debias', 'band_debias'),
        'resolution': ('FP', 'Q', 'debias', 'debias_x1.5', 'step_debias', 'band_debias', 'band_debias_x1.5',
                       'band_debias_onpolicy', 'band_step', 'band_step_x0.75', 'band_step_x1.25', 'band_step_x1.5',
                       'band_step_onpolicy', 'band_step_onpolicy_x1.25', 'qdrift', 'step_scale'),
        'transfer': ('FP', 'Q', 'ls', 'debias', 'debias_x1.5', 'band_debias', 'band_debias_onpolicy', 'band_step',
                     'band_step_onpolicy', 'qdrift', 'step_scale'),
        'state': ('FP', 'Q', 'band_step', 'band_step_onpolicy', 'state_step', 'state_step_onpolicy', 'state_gate'),
        'strength': ('FP', 'Q', 'band_step', 'state_step', 'state_step_onpolicy', 'state_step_zero', 'state_step_two'),
        'steps': ('FP', 'Q', 'band_step', 'state_step', 'state_step_onpolicy', 'state_step_zero', 'state_step_two',
                  'state_step_two_n32'),
        'ladder': ('FP', 'Q', 'band_step', 'state_step', 'state_step_onpolicy', 'state_step_zero', 'state_step_two',
                   'state_step_two_n32', 'state_step_onpolicy_two_n32')}
GATE = 0.02
RULE_NOISES, RULE_GRID = 256, (0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4)
RULE_ARM = re.compile(r'(.+)_(zero|two)(?:_n(\d+))?')
SIZE = tc.SHAPE[-1]


def pack(correction, log):
    if isinstance(correction, state.StateBandAffine):
        return {'kind': 'StateBandAffine', 'P': correction.P.cpu(), 'R': correction.R.cpu(), 'beta': correction.beta.cpu(), 'log': log}
    out = {'kind': type(correction).__name__, 'a': correction.a.detach().cpu(), 'beta': correction.beta.detach().cpu(), 'log': log}
    if hasattr(correction, 'index'):
        out['index'] = correction.index.cpu()
    return out


def unpack(value):
    kind = value['kind']
    if kind == 'StateBandAffine':
        return state.StateBandAffine(value['P'], value['R'], value['beta'], SIZE)
    if kind == 'BandTableAffine':
        return spectral.BandTableAffine.from_coefficients(value['a'], value['beta'], SIZE, index=value['index'])
    if kind == 'BandTimeAffine':
        return spectral.BandTimeAffine.from_coefficients(value['a'], value['beta'], SIZE)
    if kind == 'TableAffine':
        return tables.TableAffine.from_coefficients(value['a'], value['beta'], value['index'])
    return TimeBinAffine.from_coefficients(value['a'], value['beta'])


def fitters(cfg):
    """name -> fit(step, band, state statistics): every closed-form fit on pairs from a quantized trajectory."""
    bins = cfg['bins']
    every, dyadic = tables.time_index(cfg['steps'], 'step'), tables.time_index(cfg['steps'], 'dyadic')
    band_step = lambda band: spectral.fit_band(band, estimator='debias', index=every)
    return {'ls': lambda step, band, pair: fitting.fit_step(step, bins, 'least_squares'),
            'debias': lambda step, band, pair: fitting.fit_step(step, bins, 'debias'),
            'band_debias': lambda step, band, pair: spectral.fit_band(band, bins, 'debias'),
            'step_debias': lambda step, band, pair: tables.fit_table(step, every, 'debias'),
            'band_step': lambda step, band, pair: band_step(band),
            'band_dyadic': lambda step, band, pair: spectral.fit_band(band, estimator='debias', index=dyadic),
            'step_scale': lambda step, band, pair: tables.fit_step_scale(step),
            'state_step': lambda step, band, pair: state.fit_state(pair, dc=band_step(band)[0]),
            'state_gate': lambda step, band, pair: state.fit_state(pair, dc=band_step(band)[0], gate=GATE, fallback='identity')}


def scalars(correction):
    if isinstance(correction, state.StateBandAffine):
        return correction.P.numel() + correction.R[:, :, 1:].numel() + correction.beta.numel()
    return correction.a.numel() + correction.beta.numel()


def raw(step, band=None, pair=None):
    """The per-step moment sums, kept so that other fits can be derived without running the models again."""
    out = {'step': dict(step.sums)}
    if band is not None:
        out.update(power=dict(band.power), mean=dict(band.mean), edges=list(band.edges))
    if pair is not None:
        out['state'] = dict(pair.sums)
    return out


def calibrate(study, cfg, arms, out, bank):
    path = out / 'calibration.pt'
    if path.exists():
        return {k: unpack(v) for k, v in torch.load(path, weights_only=True).items()}
    noise = sampling.noise_bank(cfg['calibration'], tc.SHAPE, 1000 + bank)
    device = study.device

    with_state = any(name.startswith('state_') for name in arms)

    def measure(correction=None):
        started = time.perf_counter()
        correction = None if correction is None else correction.to(device)
        if with_state:
            stats = state.collect_joint(study.v_fp, study.v_q, noise, cfg['steps'], cfg['batch'], device, SIZE,
                                        correction=correction)
        else:
            stats = (*spectral.collect(study.v_fp, study.v_q, noise, cfg['steps'], cfg['batch'], device, SIZE,
                                       correction=correction), None)
        return stats, time.perf_counter() - started

    fit = {name: f for name, f in fitters(cfg).items() if with_state or not name.startswith('state_')}
    (step, band, pair), seconds = measure()
    fits = {name: f(step, band, pair) for name, f in fit.items()}
    statistics = {'quantized': raw(step, band, pair)}
    for log in (value[1] for value in fits.values()):
        log['calibration_seconds'] = seconds
    for name in arms:
        if name.endswith('_onpolicy'):
            source = name[:-len('_onpolicy')]
            (step2, band2, pair2), extra = measure(fits[source][0])
            fits[name] = fit[source](step2, band2, pair2)
            fits[name][1]['calibration_seconds'] = seconds + extra
            statistics[name] = raw(step2, band2, pair2)
    sweeps = {}
    for name in arms:
        match = RULE_ARM.fullmatch(name)
        if match:
            source, rule, count = match[1], match[2], int(match[3] or RULE_NOISES)
            if (source, count) not in sweeps:
                started = time.perf_counter()
                rows = strength.sweep(study.v_fp, study.v_q, fits[source][0], noise[:count], cfg['steps'],
                                      cfg['batch'], device, RULE_GRID)
                sweeps[source, count] = rows, time.perf_counter() - started
            rows, extra = sweeps[source, count]
            choice = strength.choose(rows, two_sided=rule == 'two')
            fits[name] = (fits[source][0].scaled(choice['strength'], bands_only=True),
                          {'method': f'{source} at a closed-loop strength, band rows only', 'rule': choice, 'sweep': rows,
                           'rule_noises': count, 'calibration_seconds': fits[source][1]['calibration_seconds'] + extra})
    if 'qdrift' in arms:
        started = time.perf_counter()
        reference = fitting.collect_step_statistics(study.v_fp, study.v_q, noise, cfg['steps'], cfg['batch'], device,
                                                    states='reference')
        fits['qdrift'] = tables.fit_qdrift(reference)
        fits['qdrift'][1]['calibration_seconds'] = time.perf_counter() - started
        statistics['reference'] = raw(reference)
    torch.save(statistics, out / 'statistics.pt')
    torch.save({k: pack(*v) for k, v in fits.items()}, path)
    base.write(out / 'calibration.json', {k: {**v[1], 'scalars': scalars(v[0])} for k, v in fits.items()})
    return {k: v[0] for k, v in fits.items()}


def arm_setup(name, study, corrections):
    if name == 'FP':
        return study.v_fp, None
    if name == 'Q':
        return study.v_q, None
    if name == 'FP+debias':
        return study.v_fp, corrections['debias']
    if name in corrections:
        return study.v_q, corrections[name]
    source, strength = name.rsplit('_x', 1)
    source = corrections[source]
    if isinstance(source, state.StateBandAffine):
        return study.v_q, source.scaled(float(strength))
    return study.v_q, spectral.scaled(source, float(strength))


def generate(study, cfg, arms, corrections, out, bank):
    path = out / 'generate.json'
    report = base.read(path) if path.exists() else {}
    noise = sampling.noise_bank(cfg['evaluation'], tc.SHAPE, 3000 + bank)
    reference = torch.load(out / 'fp.pt', weights_only=True) if (out / 'fp.pt').exists() else None
    for name in arms:
        if name in report:
            continue
        velocity, correction = arm_setup(name, study, corrections)
        correction = None if correction is None else correction.to(study.device)
        base.sync(study.device)
        started = time.perf_counter()
        if isinstance(correction, state.StateBandAffine):
            x = state.sample_state(velocity, noise, cfg['steps'], cfg['batch'], study.device, correction)
        else:
            x = sampling.sample(velocity, noise, cfg['steps'], cfg['batch'], study.device, correction)
        base.sync(study.device)
        seconds = time.perf_counter() - started
        if not torch.isfinite(x).all():
            raise RuntimeError(f'Non-finite samples in {name}')
        if name == 'FP':
            reference = x
            torch.save(x, out / 'fp.pt')
        row = {'seconds_per_image': seconds / len(x), 'endpoint_mse': float(((x - reference) ** 2).mean()),
               'clipped_fraction': float((x.abs() > 1).float().mean())}
        if name != 'FP':
            row['bands'] = spectral.leftover_noise(x.clamp(-1, 1), reference.clamp(-1, 1), noise)
        ev.save_pngs(tc.to_uint8(x), out / 'samples' / name)
        report[name] = row
        base.write(path, report)
        print(name, json.dumps({k: v for k, v in row.items() if k != 'bands'}), flush=True)
    return report


def evaluate(study, cfg, arms, generated, out, bank):
    import numpy as np
    from cleanfid import fid
    from scipy.stats import spearmanr
    device = study.device
    real = np.load(study.out / 'real_features.npy')
    model = fid.build_feature_extractor('clean', torch.device(device), use_dataparallel=False)
    counts = ev.bootstrap_counts(cfg['evaluation'], cfg['bootstrap'], 100 + bank, device)
    rows, boot = {}, {}
    for name in arms:
        cache = out / 'samples' / f'{name}.features.npy'
        if not cache.exists():
            np.save(cache, ev.folder_features(out / 'samples' / name, device, model=model))
        features = np.load(cache)
        estimator = ev.RealMMD(features, real, device)
        rows[name] = {'KID_x1000': 1000 * ev.kid_score(features, real), 'KID_unbiased_x1000': 1000 * estimator.value(),
                      'FID': ev.fid_score(features, real), 'coverage': ev.coverage(features, real, device=device),
                      **generated[name]}
        boot[name] = np.asarray(base.batched(estimator, counts))
        del estimator

    def contrast(a, b):
        delta = 1000 * (boot[a] - boot[b])
        return {'contrast': f'{a} - {b}', 'delta_KID_x1000': rows[a]['KID_unbiased_x1000'] - rows[b]['KID_unbiased_x1000'],
                'interval': ev.interval(delta)}

    damage = boot['Q'] - boot['FP']
    for name in arms:
        if name in ('FP', 'Q', 'FP+debias'):
            continue
        row = rows[name]
        row['delta_vs_Q'] = contrast(name, 'Q')
        row['recovery'] = (rows['Q']['KID_unbiased_x1000'] - row['KID_unbiased_x1000']) / \
                          (rows['Q']['KID_unbiased_x1000'] - rows['FP']['KID_unbiased_x1000'])
        row['recovery_interval'] = ev.interval([(q - c) / d for q, c, d in zip(boot['Q'], boot[name], damage) if d > 0])
    pairs = [('FP+debias', 'FP'), ('debias_x0.5', 'debias'), ('debias_x1.5', 'debias'), ('debias_x2', 'debias'),
             ('band_debias', 'debias'), ('debias_onpolicy', 'debias'), ('band_debias_onpolicy', 'band_debias'),
             ('debias', 'ls'), ('band_debias', 'ls'),
             ('band_step', 'band_debias'), ('band_step', 'debias'), ('band_step_x0.75', 'band_step'), ('band_step_x1.25', 'band_step'),
             ('band_step_x1.5', 'band_step'), ('band_step', 'debias_x1.5'), ('band_step', 'qdrift'),
             ('band_step', 'step_scale'), ('band_debias_onpolicy', 'debias_x1.5'), ('band_step_onpolicy', 'band_step'),
             ('band_dyadic', 'band_step'), ('step_debias', 'band_step'), ('band_step', 'FP'),
             ('step_debias', 'debias'), ('band_debias_x1.5', 'band_debias'), ('band_step_onpolicy_x1.25', 'band_step_onpolicy'),
             ('state_step', 'band_step'), ('state_step_onpolicy', 'band_step_onpolicy'), ('state_step_onpolicy', 'state_step'),
             ('state_gate', 'state_step'), ('state_gate', 'band_step'), ('state_step', 'FP'), ('state_step_onpolicy', 'FP'),
             ('state_step_zero', 'state_step'), ('state_step_two', 'state_step'), ('state_step_zero', 'state_step_onpolicy'),
             ('state_step_two', 'state_step_onpolicy'), ('state_step_two', 'state_step_zero'), ('state_step_zero', 'FP'),
             ('state_step_two', 'FP'), ('state_step_two_n32', 'state_step'), ('state_step_two_n32', 'state_step_onpolicy'),
             ('state_step_two_n32', 'state_step_two'), ('state_step_two_n32', 'FP'),
             ('state_step_onpolicy_two_n32', 'state_step'), ('state_step_onpolicy_two_n32', 'state_step_onpolicy'),
             ('state_step_onpolicy_two_n32', 'state_step_two_n32'), ('state_step_onpolicy_two_n32', 'FP')]
    contrasts = [contrast(a, b) for a, b in pairs if a in rows and b in rows]
    quantized = [n for n in arms if n not in ('FP', 'FP+debias')]
    fine = [abs(rows[n]['bands'][-1]['leftover_noise']) for n in quantized]
    rank = spearmanr(fine, [rows[n]['KID_unbiased_x1000'] for n in quantized])
    result = {'config': cfg, 'bank': bank, 'arms': rows, 'contrasts': contrasts,
              'damage_KID_x1000': {'value': rows['Q']['KID_unbiased_x1000'] - rows['FP']['KID_unbiased_x1000'],
                                   'interval': ev.interval(1000 * damage)},
              'leftover_vs_KID': {'arms': quantized, 'abs_finest_band_leftover': fine,
                                  'spearman': float(rank.statistic), 'p_value': float(rank.pvalue)},
              'interval': '95% percentile bootstrap over noise ids, paired across arms'}
    base.write(out / 'results.json', result)
    text = '| arm | KID×1000 | FID | coverage | end-point MSE | recovery [95%] | leftover noise, low → fine band |\n|---|---|---|---|---|---|---|\n'
    for name in arms:
        row = rows[name]
        recovery = f"{row['recovery']:.2f} [{row['recovery_interval'][0]:.2f}, {row['recovery_interval'][1]:.2f}]" if 'recovery' in row else '-'
        bands = ' '.join(f"{b['leftover_noise']:+.3f}" for b in row['bands']) if 'bands' in row else '-'
        text += (f"| {name} | {row['KID_x1000']:.2f} | {row['FID']:.2f} | {row['coverage']:.3f} | {row['endpoint_mse']:.5f} | "
                 f"{recovery} | {bands} |\n")
    text += '\n| contrast | ΔKID×1000 | 95% interval |\n|---|---|---|\n'
    for c in contrasts:
        text += f"| {c['contrast']} | {c['delta_KID_x1000']:+.2f} | [{c['interval'][0]:+.2f}, {c['interval'][1]:+.2f}] |\n"
    text += (f"\nSpearman correlation of |finest-band leftover noise| with KID over {len(quantized)} quantized-model arms: "
             f"{rank.statistic:.3f}.\nEuler {cfg['steps']} steps, simulated W{cfg['weight_bits']}A{cfg['act_bits']} "
             f"({cfg.get('quantizer', 'standin')} quantizer), "
             f"{cfg['evaluation']} images per arm, calibration seed {1000 + bank}, evaluation seed {3000 + bank}.\n")
    (out / 'results.md').write_text(text, encoding='utf-8')
    print(text.encode('ascii', 'replace').decode())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bank', type=int, required=True)
    parser.add_argument('--arms', choices=sorted(ARMS), default='full')
    parser.add_argument('--steps', type=int, help='Euler steps (default: the study step count)')
    parser.add_argument('--device', default='cuda')
    for name in ('calibration', 'evaluation', 'batch', 'bootstrap'):
        parser.add_argument(f'--{name}', type=int, help='override the study value (smoke tests)')
    args = parser.parse_args()
    study = base.Study(types.SimpleNamespace(out=args.study, device=args.device))
    cfg = dict(study.cfg)
    for name in ('steps', 'calibration', 'evaluation', 'batch', 'bootstrap'):
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    arms = ARMS[args.arms]
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = {'study': str(args.study.resolve()), 'bank': args.bank, 'arms': list(arms), 'config': cfg,
              'source_sha256': {p.name: base.sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))}}
    if (args.out / 'run.json').exists() and base.read(args.out / 'run.json') != frozen:
        raise ValueError(f'{args.out} was made with other settings or code; use a new --out')
    base.write(args.out / 'run.json', frozen)
    study.quantized()
    corrections = calibrate(study, cfg, arms, args.out, args.bank)
    generated = generate(study, cfg, arms, corrections, args.out, args.bank)
    evaluate(study, cfg, arms, generated, args.out, args.bank)


if __name__ == '__main__':
    main()
