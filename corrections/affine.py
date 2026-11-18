"""The roadmap's correction parameterizations: tiny affine maps with frozen model weights.

    TimeBinAffine   v_corrected = a[j(t), c] * v_quantized + beta[j(t), c]      (Q-step and Q-traj share it)
    FinalAffine     x_corrected = a[c] * x_final + beta[c]                      (Q-final)

Time runs from 0 (noise) to 1 (data); j(t) = floor(t * bins) are uniform time bins. Both start at the identity
(a = 1, beta = 0), so an unfitted correction reproduces the quantized sampler exactly.
"""
import json
from pathlib import Path

import torch


class TimeBinAffine(torch.nn.Module):
    def __init__(self, bins=4, channels=3):
        super().__init__()
        self.bins, self.channels = bins, channels
        self.a = torch.nn.Parameter(torch.ones(bins, channels))
        self.beta = torch.nn.Parameter(torch.zeros(bins, channels))

    def bin(self, t):
        return min(int(float(t) * self.bins), self.bins - 1)

    def forward(self, v, t):
        j = self.bin(t)
        return self.a[j].view(1, -1, 1, 1) * v + self.beta[j].view(1, -1, 1, 1)

    @classmethod
    def from_coefficients(cls, a, beta):
        out = cls(a.shape[0], a.shape[1])
        with torch.no_grad():
            out.a.copy_(a)
            out.beta.copy_(beta)
        return out


class FinalAffine(torch.nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        self.channels = channels
        self.a = torch.nn.Parameter(torch.ones(channels))
        self.beta = torch.nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        return self.a.view(1, -1, 1, 1) * x + self.beta.view(1, -1, 1, 1)

    @classmethod
    def from_coefficients(cls, a, beta):
        out = cls(a.shape[0])
        with torch.no_grad():
            out.a.copy_(a)
            out.beta.copy_(beta)
        return out


def scalars(correction):
    return sum(p.numel() for p in correction.parameters())


def tensor_bytes(correction):
    """Bytes of the correction tensors at FP32, excluding serialization and metadata."""
    return 4 * scalars(correction)


def save(correction, path, meta=None):
    """Write <path> (tensors) and <path>.json (kind, shape, byte counts, caller metadata such as fit cost)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kind = type(correction).__name__
    torch.save({'kind': kind, 'a': correction.a.detach().cpu(), 'beta': correction.beta.detach().cpu()}, path)
    info = {'kind': kind, 'shape': list(correction.a.shape), 'scalars': scalars(correction),
            'tensor_bytes_fp32': tensor_bytes(correction), 'file_bytes': path.stat().st_size, 'meta': meta or {}}
    path.with_suffix(path.suffix + '.json').write_text(json.dumps(info, indent=2, sort_keys=True) + '\n')
    return info


def load(path):
    value = torch.load(path, map_location='cpu', weights_only=True)
    cls = {'TimeBinAffine': TimeBinAffine, 'FinalAffine': FinalAffine}[value['kind']]
    return cls.from_coefficients(value['a'], value['beta'])
