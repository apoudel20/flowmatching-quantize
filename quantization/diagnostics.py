"""Quantization diagnostics on velocity(x, t) callables (all simulated, all measured on the GPU).

    endpoints        FP and Q samples from the same noise; endpoint MSE
    velocity_gain    along the quantized Euler trajectory: per-step relative velocity error and the gain
                     <v_q, v_fp> / <v_fp, v_fp> overall, per RGB channel and per spatial-frequency band
                     (the bands of corrections.spectral, so the numbers line up with the correction study)
    sensitivity      one layer quantized at a time (weights, activations, or both): endpoint MSE to FP
    act_profile      activation range of every quantized layer input per time bin, and the fraction the frozen
                     ranges clip in each bin
"""
import copy

import torch

from corrections.spectral import EDGES, band_masks
from .model import QuantLayer, _replace, euler, fp_velocity


@torch.no_grad()
def sample(velocity, noise, steps, batch, device):
    return torch.cat([euler(velocity, noise[i:i + batch].to(device), steps).cpu() for i in range(0, len(noise), batch)])


def endpoint_mse(x, x_fp):
    return float(((x - x_fp) ** 2).mean())


@torch.no_grad()
def velocity_gain(v_q, v_fp, noise, steps, batch, device, states='quantized'):
    """Per-step statistics at the same states (the quantized trajectory by default, like Q-step's fit)."""
    masks = band_masks(noise.shape[-1]).to(device)
    K = masks.shape[0]
    acc = [{'qf': torch.zeros(3, K, device=device), 'ff': torch.zeros(3, K, device=device),
            'qq': torch.zeros(3, K, device=device), 'ee': torch.zeros((), device=device)} for _ in range(steps)]
    dt = 1.0 / steps
    for i in range(0, len(noise), batch):
        x = noise[i:i + batch].to(device)
        for k in range(steps):
            t = k * dt
            a, b = v_q(x, t), v_fp(x, t)
            A, B = torch.fft.fft2(a), torch.fft.fft2(b)
            s = acc[k]
            s['qf'] += torch.einsum('bchw,khw->ck', (A * B.conj()).real, masks)
            s['ff'] += torch.einsum('bchw,khw->ck', (B * B.conj()).real, masks)
            s['qq'] += torch.einsum('bchw,khw->ck', (A * A.conj()).real, masks)
            s['ee'] += ((a - b) ** 2).sum()
            x = x + dt * (a if states == 'quantized' else b)
    rows = []
    for k, s in enumerate(acc):
        qf, ff = s['qf'].double(), s['ff'].double()
        rows.append({'step': k, 't': k * dt,
                     'rel_error': float((s['ee'] / ff.sum()).sqrt()),
                     'gain': float(qf.sum() / ff.sum()),
                     'gain_channel': (qf.sum(1) / ff.sum(1)).tolist(),
                     'gain_band': (qf.sum(0) / ff.sum(0)).tolist(),
                     'norm_ratio': float((s['qq'].double().sum() / ff.sum()).sqrt())})
    return {'states': states, 'band_edges_cycles_per_pixel': list(EDGES), 'bands': ['DC'] + [f'({a}, {b}]' for a, b in zip(EDGES[:-1], EDGES[1:])],
            'steps': rows, 'summary': summarize_gain(rows)}


def summarize_gain(rows):
    n = len(rows)
    quarters = [rows[i * n // 4:(i + 1) * n // 4] for i in range(4)]
    mean = lambda xs: sum(xs) / len(xs)
    return {'gain_by_quarter': [mean([r['gain'] for r in q]) for q in quarters],
            'finest_band_gain_by_quarter': [mean([r['gain_band'][-1] for r in q]) for q in quarters],
            'rel_error_by_quarter': [mean([r['rel_error'] for r in q]) for q in quarters],
            'last_step_gain': rows[-1]['gain'], 'last_step_gain_band': rows[-1]['gain_band']}


@torch.no_grad()
def sensitivity(fp_net, qmodel, noise, steps, batch, device, x_fp=None, parts=('both',), log=print):
    """Endpoint MSE to FP with exactly one layer of qmodel swapped into a copy of the FP net."""
    net = copy.deepcopy(fp_net).to(device).eval()
    modules = dict(net.named_modules())
    timer = qmodel.timer

    def velocity(x, t):
        timer.set(t)
        return net(torch.full((x.shape[0],), float(t), device=x.device), x)

    x_fp = sample(fp_velocity(fp_net), noise, steps, batch, device) if x_fp is None else x_fp
    rows = []
    for name, layer in qmodel.layers().items():
        row = {'layer': name}
        for part in parts:
            if part == 'weight':
                swap = QuantLayer(layer.inner, None)
            elif part == 'act':
                swap = QuantLayer(modules[name], layer.act)
            else:
                swap = layer
            if part != 'weight' and layer.act is None:
                continue
            _replace(net, name, swap)
            row[part] = endpoint_mse(sample(velocity, noise, steps, batch, device), x_fp)
            _replace(net, name, modules[name])
        rows.append(row)
        log(row)
    return rows


@torch.no_grad()
def act_profile(qmodel, noise, steps, batch, device, bins=10, reservoir=4096):
    """Per layer and time bin: observed min/max, 0.01/99.99 percentiles, and the frozen range's clipped fraction,
    along the fully quantized model's own trajectories."""
    layers = {n: l for n, l in qmodel.layers().items() if l.act is not None}
    obs = {n: [{'min': float('inf'), 'max': float('-inf'), 'samples': []} for _ in range(bins)] for n in layers}
    current = {'bin': 0}
    handles = []
    for name, layer in layers.items():
        def hook(module, inputs, name=name):
            x = inputs[0].detach().flatten()
            o = obs[name][current['bin']]
            o['min'], o['max'] = min(o['min'], float(x.min())), max(o['max'], float(x.max()))
            o['samples'].append(x[torch.randint(x.numel(), (min(reservoir, x.numel()),), device=x.device)])
        handles.append(layer.act.register_forward_pre_hook(hook))
    dt = 1.0 / steps
    try:
        for i in range(0, len(noise), batch):
            x = noise[i:i + batch].to(device)
            for k in range(steps):
                current['bin'] = min(int(k * dt * bins), bins - 1)
                x = x + dt * qmodel.velocity(x, k * dt)
    finally:
        for h in handles:
            h.remove()
    out = {}
    for name, per_bin in obs.items():
        act = layers[name].act
        rows = []
        for j, o in enumerate(per_bin):
            v = torch.cat(o['samples'])
            jb = min(int((j + 0.5) / bins * act.scale.numel()), act.scale.numel() - 1)   # frozen bin covering this one
            s, z = float(act.scale[jb]), float(act.zero[jb])
            lo, hi = -z * s, (act.cmax - z) * s
            rows.append({'t_bin': j, 'min': o['min'], 'max': o['max'],
                         'p0.01': float(torch.quantile(v, 1e-4)), 'p99.99': float(torch.quantile(v, 1 - 1e-4)),
                         'frozen_lo': lo, 'frozen_hi': hi,
                         'clipped_fraction': float(((v < lo - s / 2) | (v > hi + s / 2)).float().mean())})
        out[name] = rows
    return out
