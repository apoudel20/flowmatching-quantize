"""Fitting the three corrections on calibration noise only. Model weights stay frozen.

    fit_final   closed form, from paired end points of the quantized and full-precision samplers
    fit_step    closed form, from paired velocities at the same states (per time bin and channel)
    fit_traj    Adam through the whole corrected rollout, end-point error against the full-precision sampler

Every fit returns (correction, log); the log records model calls, updates and wall time so that calibration
cost can be reported next to quality.
"""
import time

import torch
from torch.utils.checkpoint import checkpoint

from .affine import FinalAffine, TimeBinAffine
from .sampling import euler


# ------------------------------------------------------------------------------------------------- Q-final

def fit_final(x_quantized, x_reference, method='least_squares'):
    """Per-channel affine on the final image. least_squares minimizes ||a x_q + beta - x_fp||^2 over paired end
    points; moments matches the per-channel mean and standard deviation instead (needs no pairing)."""
    started = time.perf_counter()
    q, r = x_quantized.double(), x_reference.double()
    dims = (0, 2, 3)
    mq, mr = q.mean(dims), r.mean(dims)
    vq = q.var(dims, unbiased=False)
    if method == 'least_squares':
        cov = ((q - mq.view(1, -1, 1, 1)) * (r - mr.view(1, -1, 1, 1))).mean(dims)
        a = cov / vq
    elif method == 'moments':
        a = (r.var(dims, unbiased=False) / vq).sqrt()
    else:
        raise ValueError('Unknown final-correction method')
    correction = FinalAffine.from_coefficients(a.float(), (mr - a * mq).float())
    return correction, {'method': f'final/{method}', 'pairs': len(q), 'updates': 0,
                        'fit_seconds': time.perf_counter() - started}


# -------------------------------------------------------------------------------------------------- Q-step

class StepStatistics:
    """Float64 moment sums of paired velocities (v_fp, v_q) per (sampler step, channel)."""

    KEYS = ('n', 'f', 'q', 'ff', 'qq', 'fq')

    def __init__(self, steps, channels):
        self.steps, self.channels = steps, channels
        self.sums = {k: torch.zeros(steps, channels, dtype=torch.float64) for k in self.KEYS}

    def add(self, step, v_reference, v_quantized):
        f, q = v_reference.detach().double(), v_quantized.detach().double()
        dims, s = (0, 2, 3), self.sums
        s['n'][step] += f.numel() // self.channels
        for key, value in (('f', f), ('q', q), ('ff', f * f), ('qq', q * q), ('fq', f * q)):
            s[key][step] += value.sum(dims).cpu()

    def binned(self, bins):
        index = (torch.arange(self.steps) * bins) // self.steps          # bin of t_k = k / steps
        return {k: torch.zeros(bins, self.channels, dtype=torch.float64).index_add_(0, index, v)
                for k, v in self.sums.items()}


@torch.no_grad()
def collect_step_statistics(velocity_reference, velocity_quantized, noise, steps, batch, device, states='quantized'):
    """Evaluate both models at the same states. states='quantized' follows the uncorrected quantized trajectory
    (the proposal's definition); states='reference' follows the full-precision trajectory."""
    if states not in ('quantized', 'reference'):
        raise ValueError('states must be quantized or reference')
    stats = None
    driver, other = (velocity_quantized, velocity_reference) if states == 'quantized' else (velocity_reference, velocity_quantized)
    for i in range(0, len(noise), batch):
        def on_step(k, t, x, v):
            nonlocal stats
            stats = stats or StepStatistics(steps, x.shape[1])
            w = other(x, t)
            stats.add(k, *((w, v) if states == 'quantized' else (v, w)))
        euler(driver, noise[i:i + batch].to(device), steps, on_step=on_step)
    return stats


def fit_step(stats, bins=4, estimator='least_squares'):
    """Per-(time bin, channel) affine from paired velocity moments.

    least_squares   minimizes E||a v_q + beta - v_fp||^2 (the proposal's per-step fit). With noisy v_q it shrinks:
                    a = Cov(v_fp, v_q) / Var(v_q) < 1 / gain.
    debias          inverts the regression v_q = gain * v_fp + offset: a = 1 / gain, beta = -offset / gain. Unbiased
                    restoration of the full-precision velocity; larger per-step error, no systematic attenuation.
    """
    started = time.perf_counter()
    s = stats.binned(bins)
    n = s['n']
    mf, mq = s['f'] / n, s['q'] / n
    vf, vq = s['ff'] / n - mf * mf, s['qq'] / n - mq * mq
    cov = s['fq'] / n - mf * mq
    if estimator == 'least_squares':
        a = cov / vq
        beta = mf - a * mq
    elif estimator == 'debias':
        gain = cov / vf
        a, beta = 1 / gain, -(mq - gain * mf) / gain
    else:
        raise ValueError('Unknown per-step estimator')
    correction = TimeBinAffine.from_coefficients(a.float(), beta.float())
    return correction, {'method': f'step/{estimator}', 'bins': bins, 'updates': 0,
                        'gain': (cov / vf).tolist(), 'correlation': (cov / (vf * vq).sqrt()).tolist(),
                        'fit_seconds': time.perf_counter() - started}


# -------------------------------------------------------------------------------------------------- Q-traj

def rollout(velocity, x, steps, correction, recompute=True):
    """Differentiable corrected rollout. recompute=True stores only the states and recomputes each step's graph
    in the backward pass (one step of activations in memory at a time)."""
    dt = 1.0 / steps

    def step(x, a, beta, t):
        return x + dt * (a.view(1, -1, 1, 1) * velocity(x, t) + beta.view(1, -1, 1, 1))

    for k in range(steps):
        t = k * dt
        j = correction.bin(t)
        if recompute:
            x = checkpoint(step, x, correction.a[j], correction.beta[j], t, use_reentrant=False)
        else:
            x = step(x, correction.a[j], correction.beta[j], t)
    return x


def _radial_band_masks(h, w, bands, device):
    fy = torch.fft.fftfreq(h, device=device) * h
    fx = torch.fft.rfftfreq(w, device=device) * w
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    edges = torch.linspace(0.0, float(r.max()) + 1e-6, bands + 1, device=device)
    return [m for m in ((r >= edges[b]) & (r < edges[b + 1]) for b in range(bands)) if m.any()]


def _spectral_energy_loss(x, target, masks, eps=1e-6):
    fx = torch.fft.rfft2(x.float(), norm='ortho')
    ft = torch.fft.rfft2(target.float(), norm='ortho')
    px_all = fx.real * fx.real + fx.imag * fx.imag
    pt_all = ft.real * ft.real + ft.imag * ft.imag
    total = 0.0
    for m in masks:
        px = px_all[..., m].mean(dim=(0, 2))
        pt = pt_all[..., m].mean(dim=(0, 2))
        total = total + ((torch.log(px + eps) - torch.log(pt + eps)) ** 2).mean()
    return total / len(masks)


@torch.no_grad()
def _validation_loss(velocity, noise, target, steps, batch, device, correction, loss, spectral_weight, masks, eps=1e-6):
    if loss == 'mse':
        return endpoint_error(velocity, noise, target, steps, batch, device, correction)
    mse_sum = 0.0
    px_sum = [torch.zeros(noise.shape[1], dtype=torch.float64, device=device) for _ in masks]
    pt_sum = [torch.zeros(noise.shape[1], dtype=torch.float64, device=device) for _ in masks]
    for i in range(0, len(noise), batch):
        x = euler(velocity, noise[i:i + batch].to(device), steps, correction)
        t = target[i:i + batch].to(device)
        mse_sum += float(((x - t) ** 2).sum())
        fx = torch.fft.rfft2(x.float(), norm='ortho')
        ft = torch.fft.rfft2(t.float(), norm='ortho')
        px_all = fx.real * fx.real + fx.imag * fx.imag
        pt_all = ft.real * ft.real + ft.imag * ft.imag
        for b, m in enumerate(masks):
            px_sum[b] += px_all[..., m].mean(dim=2).sum(dim=0).double()
            pt_sum[b] += pt_all[..., m].mean(dim=2).sum(dim=0).double()
    mse = mse_sum / target.numel()
    n = len(noise)
    spec = sum(float(((torch.log(px_sum[b] / n + eps) - torch.log(pt_sum[b] / n + eps)) ** 2).mean())
               for b in range(len(masks))) / len(masks)
    return float(mse + spectral_weight * spec)


@torch.no_grad()
def endpoint_error(velocity, noise, target, steps, batch, device, correction=None, final=None):
    """Mean squared end-point error against the full-precision end points (per element)."""
    total = 0.0
    for i in range(0, len(noise), batch):
        x = euler(velocity, noise[i:i + batch].to(device), steps, correction, final)
        total += float(((x - target[i:i + batch].to(device)) ** 2).sum())
    return total / target.numel()


def fit_traj(velocity_quantized, noise, target, steps, bins=4, init=None, updates=200, batch=64, lr=1e-2,
             validation=None, evaluate_every=20, seed=0, device='cuda', recompute=True, max_seconds=None,
             loss='mse', spectral_weight=0.05, spectral_bands=6):
    """Minimize E||x_K(x_0) - x_K^FP(x_0)||^2 over the correction with Adam, back-propagating through every step.

    noise/target: calibration noise and the full-precision end points for the same noise (CPU tensors).
    validation: optional (noise, target); the returned correction is the validation-best iterate (the initial
    correction included), otherwise the last one. velocity_quantized must be differentiable in x (straight-through
    activation rounding); its weights must not require gradients.
    """
    if loss not in ('mse', 'spectral_energy'):
        raise ValueError('Unknown trajectory loss')
    started = time.perf_counter()
    masks = _radial_band_masks(noise.shape[2], noise.shape[3], spectral_bands, device) if loss == 'spectral_energy' else None
    correction = (init if init is not None else TimeBinAffine(bins, noise.shape[1])).to(device)
    correction = TimeBinAffine.from_coefficients(correction.a.detach().clone(), correction.beta.detach().clone()).to(device)
    optimizer = torch.optim.Adam(correction.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    history, best = [], None

    def validate(update):
        nonlocal best
        if validation is None:
            return None
        value = _validation_loss(velocity_quantized, validation[0], validation[1], steps, batch, device, correction,
                                 loss, spectral_weight, masks)
        if best is None or value < best[0]:
            best = (value, update, correction.a.detach().clone(), correction.beta.detach().clone())
        return value

    history.append({'update': 0, 'validation': validate(0), 'seconds': time.perf_counter() - started})
    done = 0
    for update in range(1, updates + 1):
        index = torch.randint(len(noise), (batch,), generator=generator)
        x = rollout(velocity_quantized, noise[index].to(device), steps, correction, recompute)
        t_batch = target[index].to(device)
        mse_loss = ((x - t_batch) ** 2).mean()
        obj = mse_loss if loss == 'mse' else mse_loss + spectral_weight * _spectral_energy_loss(x, t_batch, masks)
        optimizer.zero_grad(set_to_none=True)
        obj.backward()
        optimizer.step()
        done = update
        if update % evaluate_every == 0 or update == updates:
            history.append({'update': update, 'train': float(obj), 'validation': validate(update),
                            'seconds': time.perf_counter() - started})
        if max_seconds is not None and time.perf_counter() - started > max_seconds:
            history.append({'update': update, 'train': float(obj), 'validation': validate(update),
                            'seconds': time.perf_counter() - started, 'stopped': 'time limit'})
            break
    if best is not None:
        correction = TimeBinAffine.from_coefficients(best[2], best[3]).to(device)
    log = {'method': 'traj', 'bins': bins, 'updates': done, 'batch': batch, 'lr': lr, 'seed': seed,
           'recompute': recompute, 'selected_update': None if best is None else best[1],
           'selected_validation': None if best is None else best[0],
           # each update: one forward rollout, plus one recomputed forward and one backward per step
           'quantized_forward_calls': done * steps * batch * (2 if recompute else 1),
           'quantized_backward_calls': done * steps * batch,
           'history': history, 'fit_seconds': time.perf_counter() - started}
    if loss != 'mse':
        log.update(loss=loss, spectral_weight=spectral_weight, spectral_bands=spectral_bands)
    return correction, log
