"""Frequency-band form of the per-step correction, on-policy calibration, and the leftover-noise diagnostic.

    BandTimeAffine   v_corrected = sum_k a[j(t), c, k] * P_k v_quantized + beta[j(t), c]

P_0 is the per-image spatial mean (the DC bin) and P_1..P_K are radial bands of the 2-D spectrum, so a single
gain per channel (TimeBinAffine) is the special case a[j, c, k] = a[j, c]. Model weights stay frozen.
"""
import copy
import time

import torch

from .fitting import StepStatistics
from .sampling import euler
from .tables import StepTable, pooled

EDGES = (0.0, 0.0625, 0.125, 0.25, 0.375, 1.0)          # radial band edges in cycles per pixel


def band_masks(size, edges=EDGES):
    """[K + 1, size, size] 0/1 masks on the fft2 grid: index 0 is the DC bin, 1..K the radial bands (lo, hi]."""
    f = torch.fft.fftfreq(size)
    radius = (f[:, None] ** 2 + f[None, :] ** 2).sqrt()
    masks = torch.stack([radius == 0] + [(radius > lo) & (radius <= hi) for lo, hi in zip(edges[:-1], edges[1:])]).float()
    if not bool((masks.sum(0) == 1).all()):
        raise ValueError('Band edges do not partition the spectrum')
    return masks


class BandTimeAffine(torch.nn.Module):
    def __init__(self, bins=4, channels=3, size=32, edges=EDGES):
        super().__init__()
        self.bins, self.channels, self.size, self.edges = bins, channels, size, tuple(edges)
        self.a = torch.nn.Parameter(torch.ones(bins, channels, len(edges)))
        self.beta = torch.nn.Parameter(torch.zeros(bins, channels))
        self.register_buffer('masks', band_masks(size, edges))

    def bin(self, t):
        return min(int(float(t) * self.bins), self.bins - 1)

    def forward(self, v, t):
        j = self.bin(t)
        scale = torch.einsum('ck,khw->chw', self.a[j], self.masks)
        return torch.fft.ifft2(torch.fft.fft2(v) * scale).real + self.beta[j].view(1, -1, 1, 1)

    @classmethod
    def from_coefficients(cls, a, beta, size, edges=EDGES):
        out = cls(a.shape[0], a.shape[1], size, edges)
        with torch.no_grad():
            out.a.copy_(a)
            out.beta.copy_(beta)
        return out


class BandTableAffine(StepTable, BandTimeAffine):
    """BandTimeAffine whose rows follow a table over sampler steps (tables.time_index)."""

    def __init__(self, index, channels=3, size=32, edges=EDGES):
        index = torch.as_tensor(index)
        super().__init__(int(index.max()) + 1, channels, size, edges)
        self.set_index(index)

    @classmethod
    def from_coefficients(cls, a, beta, size, edges=EDGES, index=None):
        out = cls(index, a.shape[1], size, edges)
        with torch.no_grad():
            out.a.copy_(a)
            out.beta.copy_(beta)
        return out


def scaled(correction, strength):
    """The correction moved toward (strength < 1) or past (strength > 1) the identity."""
    out = copy.deepcopy(correction)
    with torch.no_grad():
        out.a.copy_(1 + strength * (correction.a - 1))
        out.beta.copy_(strength * correction.beta)
    return out


class BandStatistics:
    """Float64 sums of paired velocities (v_fp, v_q): spectral power per (step, channel, radial band) and moments
    of the per-image spatial means per (step, channel)."""

    def __init__(self, steps, channels, size, edges=EDGES):
        self.steps, self.channels, self.size, self.edges = steps, channels, size, tuple(edges)
        self.masks = band_masks(size, edges)[1:].double()
        bands = len(edges) - 1
        self.power = {k: torch.zeros(steps, channels, bands, dtype=torch.float64) for k in ('ff', 'qq', 'fq')}
        self.mean = {k: torch.zeros(steps, channels, dtype=torch.float64) for k in ('n', 'f', 'q', 'ff', 'qq', 'fq')}

    def add(self, step, v_reference, v_quantized):
        f, q = v_reference.detach().double(), v_quantized.detach().double()
        masks = self.masks.to(f.device)
        spectrum_f, spectrum_q = torch.fft.fft2(f), torch.fft.fft2(q)
        for key, value in (('ff', spectrum_f.abs() ** 2), ('qq', spectrum_q.abs() ** 2),
                           ('fq', (spectrum_f * spectrum_q.conj()).real)):
            self.power[key][step] += torch.einsum('bchw,khw->ck', value, masks).cpu()
        mf, mq = f.mean((2, 3)), q.mean((2, 3))
        self.mean['n'][step] += len(f)
        for key, value in (('f', mf), ('q', mq), ('ff', mf * mf), ('qq', mq * mq), ('fq', mf * mq)):
            self.mean[key][step] += value.sum(0).cpu()

    def binned(self, bins, index=None):
        index = (torch.arange(self.steps) * bins) // self.steps if index is None else index
        return pooled(self.power, index), pooled(self.mean, index)


@torch.no_grad()
def collect(velocity_reference, velocity_quantized, noise, steps, batch, device, size, edges=EDGES, correction=None):
    """Both models at the states of the quantized sampler. With `correction` the sampler is the corrected one
    (on-policy calibration); the statistics always pair the full-precision velocity with the uncorrected quantized
    velocity at the same state. Returns (StepStatistics, BandStatistics)."""
    step_stats = band_stats = None
    for i in range(0, len(noise), batch):
        def on_step(k, t, x, v):
            nonlocal step_stats, band_stats
            if step_stats is None:
                step_stats, band_stats = StepStatistics(steps, x.shape[1]), BandStatistics(steps, x.shape[1], size, edges)
            w = velocity_reference(x, t)
            step_stats.add(k, w, v)
            band_stats.add(k, w, v)
        euler(velocity_quantized, noise[i:i + batch].to(device), steps, correction=correction, on_step=on_step)
    return step_stats, band_stats


def fit_band(stats, bins=4, estimator='debias', index=None):
    """Per-(time bin, channel, band) gains from paired spectral moments. With `index` (tables.time_index) the rows
    follow that table instead of equal time bins and a BandTableAffine is returned.

    debias          a = 1 / gain with gain = <v_fp, v_q> / <v_fp, v_fp> in the band; the offset removes the mean shift.
    least_squares   a = <v_fp, v_q> / <v_q, v_q> in the band.
    """
    started = time.perf_counter()
    power, mean = stats.binned(bins, index)
    n = mean['n']
    mf, mq = mean['f'] / n, mean['q'] / n
    vf, vq = mean['ff'] / n - mf * mf, mean['qq'] / n - mq * mq
    cov = mean['fq'] / n - mf * mq
    band_gain = power['fq'] / power['ff']
    dc_gain = cov / vf
    if estimator == 'debias':
        a = torch.cat([(1 / dc_gain).unsqueeze(-1), 1 / band_gain], -1)
        beta = -(mq - dc_gain * mf) / dc_gain
    elif estimator == 'least_squares':
        dc = cov / vq
        a = torch.cat([dc.unsqueeze(-1), power['fq'] / power['qq']], -1)
        beta = mf - dc * mq
    else:
        raise ValueError('Unknown band estimator')
    if index is None:
        correction = BandTimeAffine.from_coefficients(a.float(), beta.float(), stats.size, stats.edges)
    else:
        correction = BandTableAffine.from_coefficients(a.float(), beta.float(), stats.size, stats.edges, index)
    log = {'method': f'band/{estimator}', 'bins': len(a), 'edges': list(stats.edges), 'updates': 0,
           'gain': torch.cat([dc_gain.unsqueeze(-1), band_gain], -1).tolist(),
           'correlation': (power['fq'] / (power['ff'] * power['qq']).sqrt()).tolist(),
           'fit_seconds': time.perf_counter() - started}
    return correction, log


def leftover_noise(x, x_reference, noise, edges=EDGES):
    """Per radial band, least squares of F[x] on F[x_reference] and F[noise] over all images and channels:
    F[x] ~ gain * F[x_reference] + leftover * F[noise]. A positive leftover coefficient means the sampler did not
    finish removing the starting noise in that band. Inputs [N, C, H, W]; returns a list of dicts, low band first."""
    masks = band_masks(x.shape[-1], edges)[1:].bool()
    fx, fr, fn = (torch.fft.fft2(v.double()) for v in (x, x_reference, noise))
    out = []
    for mask in masks:
        a, s, z = fx[..., mask].reshape(-1), fr[..., mask].reshape(-1), fn[..., mask].reshape(-1)
        design = torch.stack([s, z], 1)
        coef = torch.linalg.lstsq(design, a.unsqueeze(1)).solution.squeeze(1)
        energy = (s.abs() ** 2).sum()
        out.append({'signal_gain': float(coef[0].real), 'leftover_noise': float(coef[1].real),
                    'residual_over_reference_energy': float(((a - design @ coef).abs() ** 2).sum() / energy),
                    'energy_over_reference': float((a.abs() ** 2).sum() / energy)})
    return out
