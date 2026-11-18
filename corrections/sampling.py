"""Euler sampling with an optional velocity correction and final-image correction.

A model is any callable velocity(x, t) -> v with x of shape [B, C, H, W] and t a float in [0, 1] shared by the
batch (0 = noise, 1 = data). This is the only interface the corrections need from the full-precision sampler and
from the quantized model.
"""
import torch


def euler(velocity, x, steps, correction=None, final=None, on_step=None):
    """x_{k+1} = x_k + (1 / steps) * v~(x_k, t_k), t_k = k / steps; returns the final sample.

    correction(v, t) rewrites the velocity (TimeBinAffine); final(x) rewrites the end point (FinalAffine);
    on_step(k, t, x, v) observes the state and the uncorrected velocity before each update.
    """
    dt = 1.0 / steps
    for k in range(steps):
        t = k * dt
        v = velocity(x, t)
        if on_step is not None:
            on_step(k, t, x, v)
        if correction is not None:
            v = correction(v, t)
        x = x + dt * v
    return x if final is None else final(x)


@torch.no_grad()
def sample(velocity, noise, steps, batch, device, correction=None, final=None):
    """Batched no-grad sampling of a noise bank [N, C, H, W] kept on the CPU; returns the samples on the CPU."""
    out = []
    for i in range(0, len(noise), batch):
        out.append(euler(velocity, noise[i:i + batch].to(device), steps, correction, final).cpu())
    return torch.cat(out)


def noise_bank(count, shape, seed):
    """Deterministic standard-normal bank; banks with different seeds are disjoint by construction."""
    return torch.randn(count, *shape, generator=torch.Generator().manual_seed(seed))
