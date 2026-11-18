"""Corrections whose rows follow a table over sampler steps, and published per-step rules as comparison arms.

    time_index       the row of every sampler step: equal time bins, one row per step, or bins that halve toward the end
    TableAffine      TimeBinAffine with that table instead of equal time bins
    fit_table        the per-step fits of fitting.fit_step on any table
    fit_qdrift       Q-Drift (Ryu et al., arXiv 2603.18095): one drift factor per step and channel from the residual
                     variance of the quantization error; it never weakens the step
    fit_step_scale   one least-squares scale per step and channel, shrunk toward 1, in the manner of TAC-Diffusion
                     (Yao et al., arXiv 2407.03917); their input bias correction is not ported

The two published rules are ports from the papers' equations to the Euler flow sampler, not the authors' code.
"""
import time

import torch

from .affine import TimeBinAffine


def time_index(steps, kind='uniform', bins=4):
    """Row of each sampler step k (t_k = k / steps).

    uniform   equal time bins (the roadmap's parameterization)
    step      one row per step
    dyadic    rows that halve toward the end: 1 step to go, 2-3, 4-7, 8-15, ...
    """
    if kind == 'uniform':
        return (torch.arange(steps) * bins) // steps
    if kind == 'step':
        return torch.arange(steps)
    if kind == 'dyadic':
        level = torch.tensor([(steps - k).bit_length() - 1 for k in range(steps)])
        return level.max() - level
    raise ValueError('Unknown time index')


class StepTable:
    """Mixin: the row is looked up from the sampler step k = round(t * steps)."""

    def set_index(self, index):
        self.register_buffer('index', torch.as_tensor(index).long())

    def bin(self, t):
        steps = len(self.index)
        return int(self.index[min(int(float(t) * steps + 0.5), steps - 1)])


class TableAffine(StepTable, TimeBinAffine):
    def __init__(self, index, channels=3):
        index = torch.as_tensor(index)
        super().__init__(int(index.max()) + 1, channels)
        self.set_index(index)

    @classmethod
    def from_coefficients(cls, a, beta, index):
        out = cls(index, a.shape[1])
        with torch.no_grad():
            out.a.copy_(a)
            out.beta.copy_(beta)
        return out


def pooled(sums, index):
    """Sum per-step moment tensors [steps, ...] into the rows of a table."""
    rows = int(index.max()) + 1
    return {k: torch.zeros(rows, *v.shape[1:], dtype=v.dtype).index_add_(0, index, v) for k, v in sums.items()}


def fit_table(stats, index, estimator='debias'):
    """fitting.fit_step on the rows of a table: per-(row, channel) affine from paired velocity moments."""
    started = time.perf_counter()
    s = pooled(stats.sums, index)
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
    correction = TableAffine.from_coefficients(a.float(), beta.float(), index)
    return correction, {'method': f'table/{estimator}', 'rows': len(a), 'updates': 0, 'gain': (cov / vf).tolist(),
                        'correlation': (cov / (vf * vq).sqrt()).tolist(), 'fit_seconds': time.perf_counter() - started}


def fit_qdrift(stats, channelwise=True):
    """Q-Drift's Euler rule x <- x + dsigma * (1 + c_i) * v_q with c_i = |dsigma_i| / (2 sigma_i) * V_i.

    sigma_i = 1 - t_i is the noise level of the interpolation, |dsigma_i| = 1 / steps, and V_i is the variance of
    the quantization error v_q - v_fp left after conditioning on v_q, per coordinate, under a joint Gaussian with
    one variance per block. The paper estimates V per channel and applies the factors channel-wise (its Algorithm
    1); channelwise=False pools the channels into one factor per step. The paper collects the pairs along the
    full-precision trajectory: pass statistics from collect_step_statistics(..., states='reference').
    """
    started = time.perf_counter()
    s = stats.sums if channelwise else {k: v.sum(1, keepdim=True) for k, v in stats.sums.items()}
    n = s['n']
    mf, mq = s['f'] / n, s['q'] / n
    vf, vq = s['ff'] / n - mf * mf, s['qq'] / n - mq * mq
    cov = s['fq'] / n - mf * mq
    residual = (vf - cov * cov / vq).clamp_min(0)                    # Var(v_q - v_fp | v_q) = Var(v_fp | v_q)
    k = torch.arange(stats.steps, dtype=torch.float64).unsqueeze(1)
    c = residual / (2 * (stats.steps - k))                           # (1 / steps) / (2 * (1 - k / steps)) * V
    a = (1 + c).expand(stats.steps, stats.channels)
    correction = TableAffine.from_coefficients(a.float(), torch.zeros(stats.steps, stats.channels),
                                               time_index(stats.steps, 'step'))
    return correction, {'method': 'qdrift', 'channelwise': channelwise, 'updates': 0, 'residual_variance': residual.tolist(),
                        'drift_factor': (1 + c).tolist(), 'fit_seconds': time.perf_counter() - started}


def fit_step_scale(stats, shrinkage=0.0):
    """Per sampler step and channel, the scale minimizing E|a v_q - v_fp|^2 + shrinkage * (a - 1)^2 on raw second
    moments (no offset): a = (E[v_q v_fp] + shrinkage) / (E[v_q^2] + shrinkage)."""
    started = time.perf_counter()
    s = stats.sums
    a = (s['fq'] / s['n'] + shrinkage) / (s['qq'] / s['n'] + shrinkage)
    correction = TableAffine.from_coefficients(a.float(), torch.zeros(stats.steps, stats.channels),
                                               time_index(stats.steps, 'step'))
    return correction, {'method': 'step_scale', 'shrinkage': shrinkage, 'updates': 0, 'scale': a.tolist(),
                        'fit_seconds': time.perf_counter() - started}
