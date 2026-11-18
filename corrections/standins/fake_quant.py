"""Minimal simulated quantization for the torchcfm UNet (stand-in for the team's quantizer).

Layers: every Conv2d except the input stem and the output convolution. Attention (Conv1d), time-embedding Linears,
normalization and the two excluded convolutions stay in full precision.
Weights: symmetric uniform, per output channel, rounded once and frozen. The clipping value per channel is either
max|w| (weight_clip='max') or the fraction of max|w| from a 0.30..1.00 grid that minimizes the squared rounding
error of that channel (weight_clip='mse', the usual post-training choice at 4 bits); scale = clip / (2^(bits-1) - 1).
Activations: the input of each quantized convolution, symmetric uniform, one scale per layer shared by all time
steps, scale = clip / (2^(bits-1) - 1) with clip the largest 99.99th percentile of |input| seen while the
weight-quantized model samples the calibration noise. Rounding is straight-through for gradients.
Arithmetic stays FP32: this simulates the values of a W<bits>A<bits> model, not its storage or speed.
"""
import copy

import torch


class QuantConv2d(torch.nn.Module):
    def __init__(self, conv, weight_bits, act_bits, weight_clip='max'):
        super().__init__()
        self.conv, self.weight_bits, self.act_bits = conv, weight_bits, act_bits
        if weight_bits is not None:
            levels = 2 ** (weight_bits - 1) - 1
            with torch.no_grad():
                w = conv.weight
                top = w.abs().amax((1, 2, 3), keepdim=True).clamp_min(1e-12)
                rounded = lambda clip: (w / (clip / levels)).round().clamp(-levels, levels) * (clip / levels)
                best = rounded(top)
                if weight_clip == 'mse':
                    error = ((best - w) ** 2).sum((1, 2, 3), keepdim=True)
                    for fraction in torch.linspace(0.30, 0.95, 14):
                        candidate = rounded(float(fraction) * top)
                        e = ((candidate - w) ** 2).sum((1, 2, 3), keepdim=True)
                        best, error = torch.where(e < error, candidate, best), torch.minimum(e, error)
                elif weight_clip != 'max':
                    raise ValueError('weight_clip must be max or mse')
                w.copy_(best)
        self.register_buffer('clip', torch.zeros(()))
        self.observe = False

    def forward(self, x):
        if self.observe:
            flat = x.detach().abs().flatten()
            if flat.numel() > 1_000_000:          # torch.quantile has an input-size limit; subsample evenly
                flat = flat[:: flat.numel() // 1_000_000 + 1]
            self.clip.copy_(torch.maximum(self.clip, torch.quantile(flat.float(), 0.9999)))
        elif self.act_bits is not None:
            if float(self.clip) <= 0:
                raise RuntimeError('Activation ranges are not calibrated')
            levels = 2 ** (self.act_bits - 1) - 1
            scale = self.clip / levels
            rounded = (x / scale).round().clamp(-levels - 1, levels) * scale
            x = x + (rounded - x).detach()
        return self.conv(x)


def quantized_layers(net):
    return [m for m in net.modules() if isinstance(m, QuantConv2d)]


def quantize(net, weight_bits=4, act_bits=8, weight_clip='max', keep=()):
    """Return a quantized copy of the full-precision UNet; the original is left unchanged. weight_bits or act_bits
    None leaves that side in full precision; keep lists layer names that stay in full precision."""
    net = copy.deepcopy(net)
    convs = [(name, m) for name, m in net.named_modules() if isinstance(m, torch.nn.Conv2d)]
    skip = {convs[0][0], convs[-1][0], *keep}
    for name, module in convs:
        if name in skip:
            continue
        parent = net
        *path, leaf = name.split('.')
        for part in path:
            parent = getattr(parent, part)
        setattr(parent, leaf, QuantConv2d(module, weight_bits, act_bits, weight_clip))
    return net.eval().requires_grad_(False)


@torch.no_grad()
def calibrate(net, velocity, noise, steps, batch, device):
    """Record activation clipping ranges along the weight-quantized model's own Euler trajectories."""
    from ..sampling import euler
    layers = quantized_layers(net)
    for layer in layers:
        layer.observe = True
    for i in range(0, len(noise), batch):
        euler(velocity, noise[i:i + batch].to(device), steps)
    for layer in layers:
        layer.observe = False
    return manifest(net)


def manifest(net):
    """Layer and precision manifest with a theoretical packed-size estimate (not a measured checkpoint size)."""
    rows, quantized_params = [], 0
    for name, module in net.named_modules():
        if isinstance(module, QuantConv2d):
            n = module.conv.weight.numel()
            quantized_params += n
            rows.append({'layer': name, 'weights': n, 'weight_bits': module.weight_bits,
                         'act_bits': module.act_bits, 'act_clip': float(module.clip)})
    total = sum(p.numel() for p in net.parameters())
    scales = sum(m.conv.weight.shape[0] for m in quantized_layers(net))
    bits = sum(r['weights'] * (r['weight_bits'] or 32) for r in rows) + 32 * (total - quantized_params + scales + len(rows))
    return {'layers': rows, 'parameters': total, 'quantized_parameters': quantized_params,
            'theoretical_packed_bytes': bits // 8, 'full_precision_bytes': 4 * total}
