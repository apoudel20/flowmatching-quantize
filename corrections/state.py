"""State-aware band corrections: the quantized velocity as a linear response to the full-precision velocity and
the sampler state.

Per (sampler step, channel, radial band), on paired evaluations of the two models at the same state x:

    F[v_q] = A * F[v_fp] + B * F[x] + residual                  (least squares, fit_state)
    F[v~]  = (F[v_q] - B * F[x]) / A                            (the correction, StateBandAffine)

Special cases, with t from 0 = noise to 1 = data: velocity scaling by g is A = g, B = 0 (the band-wise gain inversion
of spectral.fit_band); scaling the data prediction x + (1 - t) v by g is A = g, B = -(1 - g) / (1 - t); scaling the
noise prediction x - t v by h is A = h, B = (1 - h) / t. The fit therefore does not need a choice of prediction
space. Where the state and the full-precision velocity are nearly collinear in a cell (high noise, fine bands) the
state term rests on a small orthogonal component; `gate` switches it off there and uses a fallback instead.

    StateStatistics     float64 sums of Re(F[a] conj F[b]) for a, b in (v_fp, v_q, x)
    collect_state       both models at the states of the (optionally corrected) quantized sampler
    collect_joint       the same pass, also filling the statistics of the velocity-only fits
    fit_state           A, B per cell, optional conditioning gate, DC row and offset from a band table
    StateBandAffine     the correction; called as correction(v, x, k)
    euler_state, sample_state   Euler sampling with a correction that sees the state
"""
import time

import torch

from .fitting import StepStatistics
from .spectral import EDGES, BandStatistics, band_masks

KEYS = ('ff', 'qq', 'fq', 'xx', 'xf', 'xq')


class StateStatistics:
    def __init__(self, steps, channels, size, edges=EDGES):
        self.steps, self.channels, self.size, self.edges = steps, channels, size, tuple(edges)
        self.masks = band_masks(size, edges)[1:].double()
        self.sums = {k: torch.zeros(steps, channels, len(self.masks), dtype=torch.float64) for k in KEYS}

    def add(self, step, v_reference, v_quantized, x):
        spectra = {'f': torch.fft.fft2(v_reference.detach().double()), 'q': torch.fft.fft2(v_quantized.detach().double()),
                   'x': torch.fft.fft2(x.detach().double())}
        masks = self.masks.to(x.device)
        for key in KEYS:
            product = (spectra[key[0]] * spectra[key[1]].conj()).real
            self.sums[key][step] += torch.einsum('bchw,khw->ck', product, masks).cpu()


class StateBandAffine(torch.nn.Module):
    """F[v~] = P * F[v] - R * F[x] + offset with one row per sampler step; index 0 of the last axis is the DC bin."""

    def __init__(self, inverse, state, beta, size, edges=EDGES):
        super().__init__()
        self.register_buffer('P', inverse.float())                      # [steps, channels, bands + 1]
        self.register_buffer('R', state.float())
        self.register_buffer('beta', beta.float())                      # [steps, channels]
        self.register_buffer('masks', band_masks(size, edges))
        self.size, self.edges = size, tuple(edges)

    def forward(self, v, x, k):
        p = torch.einsum('ck,khw->chw', self.P[k], self.masks)
        r = torch.einsum('ck,khw->chw', self.R[k], self.masks)
        return torch.fft.ifft2(torch.fft.fft2(v) * p - torch.fft.fft2(x) * r).real + self.beta[k].view(1, -1, 1, 1)

    def scaled(self, strength, bands_only=False):
        """The correction moved toward (strength < 1) or past (strength > 1) the identity. bands_only keeps the DC
        row (a velocity-only gain) and the offset as fitted and moves the radial-band rows only."""
        inverse, beta = 1 + strength * (self.P - 1), strength * self.beta
        if bands_only:
            inverse[..., 0], beta = self.P[..., 0], self.beta
        return StateBandAffine(inverse, strength * self.R, beta, self.size, self.edges)


def with_state(correction):
    """A correction called as correction(v, x, k, t): state-aware ones get (v, x, k), time-based ones (v, t)."""
    if correction is None:
        return None
    if isinstance(correction, StateBandAffine):
        return lambda v, x, k, t: correction(v, x, k)
    return lambda v, x, k, t: correction(v, t)


def euler_state(velocity, x, steps, correction=None, on_step=None):
    """sampling.euler (same arithmetic) for a state-aware or a time-based correction; on_step sees the uncorrected
    velocity."""
    fix, dt = with_state(correction), 1.0 / steps
    for k in range(steps):
        t = k * dt
        v = velocity(x, t)
        if on_step is not None:
            on_step(k, t, x, v)
        if fix is not None:
            v = fix(v, x, k, t)
        x = x + dt * v
    return x


@torch.no_grad()
def sample_state(velocity, noise, steps, batch, device, correction=None):
    out = []
    for i in range(0, len(noise), batch):
        out.append(euler_state(velocity, noise[i:i + batch].to(device), steps, correction).cpu())
    return torch.cat(out)


@torch.no_grad()
def collect_state(velocity_reference, velocity_quantized, noise, steps, batch, device, size, edges=EDGES, correction=None):
    """Both models at the states of the quantized sampler; with `correction` (a StateBandAffine) the sampler is the
    corrected one. The statistics always pair the full-precision velocity with the uncorrected quantized velocity."""
    stats = None
    for i in range(0, len(noise), batch):
        def on_step(k, t, x, v):
            nonlocal stats
            if stats is None:
                stats = StateStatistics(steps, x.shape[1], size, edges)
            stats.add(k, velocity_reference(x, t), v, x)
        euler_state(velocity_quantized, noise[i:i + batch].to(device), steps, correction, on_step)
    return stats


@torch.no_grad()
def collect_joint(velocity_reference, velocity_quantized, noise, steps, batch, device, size, edges=EDGES, correction=None):
    """One pass for every closed-form fit: (StepStatistics, BandStatistics, StateStatistics) at the states of the
    quantized sampler, optionally corrected by a state-aware or a time-based correction."""
    step = band = pair = None
    for i in range(0, len(noise), batch):
        def on_step(k, t, x, v):
            nonlocal step, band, pair
            if step is None:
                step, band = StepStatistics(steps, x.shape[1]), BandStatistics(steps, x.shape[1], size, edges)
                pair = StateStatistics(steps, x.shape[1], size, edges)
            w = velocity_reference(x, t)
            step.add(k, w, v)
            band.add(k, w, v)
            pair.add(k, w, v, x)
        euler_state(velocity_quantized, noise[i:i + batch].to(device), steps, correction, on_step)
    return step, band, pair


def fit_state(stats, dc=None, gate=None, fallback='identity', floor=0.3):
    """Returns (StateBandAffine, log).

    dc        a band table with one row per step (spectral.BandTableAffine) whose DC scale and offset are reused;
              None leaves the spatial mean uncorrected.
    gate      None, or a threshold tau: the state-aware cell is used where 1 - rho^2 >= tau, rho being the
              correlation of F[v_fp] and F[x] in the cell; elsewhere the fallback is used.
    fallback  'identity' (leave the cell alone) or 'velocity' (velocity gain inversion, 1 / (fq / ff)).
    floor     lower bound on A before inversion.
    """
    started = time.perf_counter()
    V, Q, C, X, Xf, Xq = (stats.sums[k] for k in KEYS)
    det = V * X - Xf ** 2
    A, B = (C * X - Xq * Xf) / det, (V * Xq - Xf * C) / det
    floored = int((A < floor).sum())
    A = A.clamp_min(floor)
    inverse, state = 1 / A, B / A
    conditioning = 1 - Xf ** 2 / (V * X)
    used = torch.ones_like(A, dtype=torch.bool)
    if gate is not None:
        if fallback not in ('identity', 'velocity'):
            raise ValueError('Unknown fallback')
        used = conditioning >= gate
        other = torch.ones_like(A) if fallback == 'identity' else V / C
        inverse, state = torch.where(used, inverse, other), torch.where(used, state, torch.zeros_like(state))
    steps, channels = A.shape[:2]
    if dc is None:
        dc_scale, beta = torch.ones(steps, channels, 1, dtype=A.dtype), torch.zeros(steps, channels)
    else:
        if len(dc.index) != steps or not torch.equal(dc.index.cpu(), torch.arange(steps)):
            raise ValueError('The DC table must have one row per sampler step')
        dc_scale, beta = dc.a.detach().double().cpu()[:, :, :1], dc.beta.detach().cpu()
    correction = StateBandAffine(torch.cat([dc_scale, inverse], -1), torch.cat([torch.zeros_like(dc_scale), state], -1),
                                 beta, stats.size, stats.edges)
    pooled = {k: v.sum(1) for k, v in stats.sums.items()}
    Vp, Qp, Cp, Xp, Xfp, Xqp = (pooled[k] for k in KEYS)
    detp = Vp * Xp - Xfp ** 2
    Ap, Bp = (Cp * Xp - Xqp * Xfp) / detp, (Vp * Xqp - Xfp * Cp) / detp
    log = {'method': 'state/least-squares inverse', 'gate': gate, 'fallback': fallback if gate is not None else None,
           'floor': floor, 'cells_floored': floored, 'cells_with_state_term': float(used.double().mean()),
           'scalars': int(2 * used.sum() + (~used).sum() * (fallback == 'velocity')),
           'pooled_A': Ap.tolist(), 'pooled_B': Bp.tolist(), 'pooled_velocity_gain': (Cp / Vp).tolist(),
           'pooled_r2_velocity_only': (Cp ** 2 / (Vp * Qp)).tolist(),
           'pooled_r2_with_state': ((Ap * Cp + Bp * Xqp) / Qp).tolist(),
           'conditioning_min_per_step': conditioning.flatten(1).min(1).values.tolist(),
           'fit_seconds': time.perf_counter() - started}
    return correction, log
