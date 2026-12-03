"""Closed-loop choice of one scalar strength for a fitted state-aware band table.

The least-squares table of state.fit_state is fitted at the states of the uncorrected quantized sampler, so it does
not see what its own correction does to later states; run in closed loop it under-corrects. The table is therefore
moved along the line through the identity, T_s = table.scaled(s, bands_only=True) (s = 0: no band correction,
s = 1: the least-squares table), each T_s is run through the whole sampler on a few calibration noises, and the end
states are compared with the full-precision end states of the same noises. Per radial band (spectral.leftover_noise)

    F[x_s] ~ gain * F[x_fp] + leftover * F[noise]

with targets gain = 1 and leftover = 0. No image is decoded and no feature network is used.

    sweep       end-state diagnostics of T_s for each strength of a grid
    crossing    where a curve over the grid first reaches a target (linear interpolation)
    choose      the strength at which the band-mean leftover noise reaches zero; optionally the two-sided stop

two_sided=True stops at the first of "leftover reaches 0" and "gain reaches 1": under heavy damage the band mean of
the leftover noise can reach zero by cancellation between bands while the signal gain overshoots.

Status (CIFAR-10, W5A8 stand-in quantizer, 5,000 images per arm, banks 14-21, which no earlier run had used; the
table is in README.md). python -m corrections.mechanism --arms strength, 50 steps: I-CFM strength 1.48, KID x1000
7.67 -> 4.87 (FP 3.89), below on-policy re-measurement (5.55); OT-CFM strength 1.18, 4.10 -> 3.91 (FP 4.20). The
two-sided stop made the same choice as the zero crossing in every run.
Step counts (--arms steps and ladder, I-CFM, fresh banks 16-21): the gain over the table holds at 30, 40, 50 and 100
steps (10.21 -> 7.58, 8.51 -> 5.45, 7.42 -> 4.48, 6.99 -> 4.68) and is small or absent at 20 steps (16.08 -> 15.88 and
16.23 -> 15.54; on-policy re-measurement is better there, 14.94 and 14.97). At 20 steps every band table stays far
from full precision, so the limit is the table family. A sweep on 32 noises gives the same result as one on 256 from
40 steps up and costs less calibration time than one on-policy re-measurement (298 s against 498 s at 50 steps; 614 s
with 256 noises). The rule replaces on-policy re-measurement: applied to the on-policy table it is worse than applied
to the least-squares table at 20, 30 and 40 steps.
"""
import torch

from . import spectral, state


def crossing(strengths, values, target=0.0, falling=True):
    """First strength at which values come down to target (falling=True), come up to it (falling=False) or reach
    it from either side (falling=None), by linear interpolation between neighbouring grid points; None if they
    never do. A curve that starts at or beyond the target returns the smallest strength."""
    pairs = sorted((s, v - target) for s, v in zip(strengths, values))
    if falling is None:
        falling = pairs[0][1] > 0
    sign = 1.0 if falling else -1.0
    pairs = [(s, sign * v) for s, v in pairs]
    if pairs[0][1] <= 0:
        return float(pairs[0][0])
    for (s0, v0), (s1, v1) in zip(pairs, pairs[1:]):
        if v0 > 0 >= v1:
            return float(s0 + (s1 - s0) * v0 / (v0 - v1))
    return None


@torch.no_grad()
def sweep(velocity_reference, velocity_quantized, table, noise, steps, batch, device, strengths, bands_only=True):
    """One row per strength: per-band leftover noise, signal gain and energy over the reference of the end states of
    the quantized sampler under table.scaled(strength), and the relative squared error to the reference end states."""
    reference = state.sample_state(velocity_reference, noise, steps, batch, device)
    variance, rows = reference.var(), []
    for s in strengths:
        x = state.sample_state(velocity_quantized, noise, steps, batch, device, table.scaled(s, bands_only).to(device))
        bands = spectral.leftover_noise(x, reference, noise)
        rows.append({'strength': float(s), 'finite': bool(torch.isfinite(x).all()),
                     'leftover_noise': [band['leftover_noise'] for band in bands],
                     'signal_gain': [band['signal_gain'] for band in bands],
                     'band_energy_over_reference': [band['energy_over_reference'] for band in bands],
                     'relative_squared_error': float(((x - reference) ** 2).mean() / variance)})
    return rows


def choose(rows, two_sided=False):
    """The strength for the rows of sweep(). 'zero' is where the mean over the bands of the leftover noise comes
    down to 0, 'unit_gain' where the mean signal gain reaches 1 from whichever side it starts on (each None if never
    on the grid). The choice is 'zero', or with two_sided the smaller of the two; 'edge' is True if nothing is
    reached (the choice is then the largest strength of the grid) or if the choice is the smallest strength."""
    usable = sorted((row for row in rows if row['finite']), key=lambda row: row['strength'])
    mean = lambda key: [sum(row[key]) / len(row[key]) for row in usable]
    grid = [row['strength'] for row in usable]
    out = {'zero': crossing(grid, mean('leftover_noise'), 0.0, falling=True),
           'unit_gain': crossing(grid, mean('signal_gain'), 1.0, falling=None)}
    reached = [v for v in ((out['zero'], out['unit_gain']) if two_sided else (out['zero'],)) if v is not None]
    out['strength'] = round(min(reached), 2) if reached else grid[-1]
    out['edge'] = not reached or out['strength'] == grid[0]
    return out
