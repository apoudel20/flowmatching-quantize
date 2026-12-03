"""Quantized torchcfm UNet behind the corrections' interface, velocity(x, t) -> v.

    model = build(fp_net, cfg, device)      # quantize weights once, calibrate activation ranges, freeze
    v = model.velocity(x, t)                # x [B, 3, 32, 32], t one float in [0, 1] (0 noise, 1 data)
    model.save(path); model = load(fp_net, path, device)

Calibration: the GPTQ Hessians H = E[x x^T] come from the full-precision model's Euler trajectories; the
activation ranges come from the weight-quantized model's own trajectories (inputs as the deployed model sees
them). Both use the calibration bank (seed cfg.calib_seed), which is disjoint from the correction study's banks.
Arithmetic stays FP32: this simulates the values of the quantized model, not its storage or speed.
"""
import copy
import time

import torch

from . import core
from .config import QuantConfig, layer_kind, selected

SHAPE = (3, 32, 32)


def noise_bank(count, seed, shape=SHAPE):
    return torch.randn(count, *shape, generator=torch.Generator().manual_seed(seed))


def fp_velocity(net):
    def call(x, t):
        return net(torch.full((x.shape[0],), float(t), device=x.device, dtype=x.dtype), x)
    return call


def euler(velocity, x, steps):
    dt = 1.0 / steps
    for k in range(steps):
        x = x + dt * velocity(x, k * dt)
    return x


class QuantLayer(torch.nn.Module):
    """A frozen layer whose weight already holds the decoded quantized values, with its input quantizer."""

    def __init__(self, inner, act=None):
        super().__init__()
        self.inner, self.act = inner, act

    def forward(self, x):
        return self.inner(x if self.act is None else self.act(x))


def _replace(net, name, module):
    parent = net
    *path, leaf = name.split('.')
    for part in path:
        parent = getattr(parent, part)
    setattr(parent, leaf, module)


class QuantizedUNet(torch.nn.Module):
    def __init__(self, net, cfg, names, packed, timer, report):
        super().__init__()
        self.net, self.cfg, self.names, self.packed, self.timer, self.report = net, cfg, names, packed, timer, report

    def velocity(self, x, t):
        self.timer.set(t)
        return self.net(torch.full((x.shape[0],), float(t), device=x.device, dtype=x.dtype), x)

    def forward(self, x, t):
        return self.velocity(x, t)

    def layers(self):
        modules = dict(self.net.named_modules())
        return {name: modules[name] for name in self.names}

    def act_mode(self, mode):
        for layer in self.layers().values():
            if layer.act is not None:
                layer.act.mode = mode

    def manifest(self):
        from .accounting import manifest
        return manifest(self)

    def save(self, path):
        from .packing import save
        return save(self, path)


@torch.no_grad()
def hessians(fp_net, names, noise, steps, batch, device, log=print):
    """H = E[x x^T] of each named layer's input columns along the FP Euler trajectories (all steps)."""
    modules = dict(fp_net.named_modules())
    H, count = {}, {}

    def hook(name):
        def record(module, inputs):
            X = core.unfold_input(module, inputs[0].detach().float())
            if name not in H:
                H[name] = torch.zeros(X.shape[0], X.shape[0], device=X.device)
                count[name] = 0
            H[name].addmm_(X, X.T)
            count[name] += X.shape[1]
        return record

    handles = [modules[n].register_forward_pre_hook(hook(n)) for n in names]
    try:
        v = fp_velocity(fp_net)
        for i in range(0, len(noise), batch):
            euler(v, noise[i:i + batch].to(device), steps)
            log(f'hessians: {min(i + batch, len(noise))}/{len(noise)} trajectories')
    finally:
        for h in handles:
            h.remove()
    return {n: H[n] / count[n] for n in names}


def weight_stats(w, q, H=None):
    e = (q - w).double()
    out = {'mse': float((e ** 2).mean()), 'sqnr_db': float(10 * torch.log10((w.double() ** 2).sum() / (e ** 2).sum().clamp_min(1e-30)))}
    if H is not None:          # relative output error on the calibration inputs: tr(E H E^T) / tr(W H W^T)
        H = H.double()
        out['output_rel_error'] = float(((e @ H) * e).sum() / ((w.double() @ H) * w.double()).sum())
    return out


@torch.no_grad()
def build(fp_net, cfg, device='cuda', batch=128, calib_noise=None, steps=None, hessian_batch=32, log=print,
          hessian_cache=None):
    """Quantize a copy of fp_net (left unchanged) and return a frozen QuantizedUNet."""
    cfg = cfg if isinstance(cfg, QuantConfig) else QuantConfig.from_json(cfg)
    steps = steps or cfg.calib_steps
    noise = noise_bank(cfg.calib_samples, cfg.calib_seed) if calib_noise is None else calib_noise
    fp_net = fp_net.to(device).eval()
    net = copy.deepcopy(fp_net).eval().requires_grad_(False)
    names = selected(net, cfg)
    modules = dict(net.named_modules())
    timer = core.Bin(cfg.act_time_bins)
    report = {'config': cfg.to_json(), 'calibration': {'noises': len(noise), 'steps': steps, 'seed': cfg.calib_seed},
              'weights': {}, 'activations': {}, 'seconds': {}}
    packed = {}
    if cfg.weight_bits is not None:
        H = None
        if cfg.weight_method == 'gptq':
            started = time.perf_counter()
            H = hessian_cache if hessian_cache is not None else hessians(fp_net, names, noise, steps, hessian_batch, device, log)
            report['seconds']['hessians'] = time.perf_counter() - started
        started = time.perf_counter()
        for name in names:
            m = modules[name]
            w2d = m.weight.reshape(m.weight.shape[0], -1).float()
            res = core.gptq(w2d, H[name].to(device), cfg) if H is not None else core.rtn(w2d, cfg)
            report['weights'][name] = {'kind': layer_kind(name, m), 'shape': list(m.weight.shape),
                                       **weight_stats(w2d, res['weight'], None if H is None else H[name].to(device))}
            m.weight.copy_(res['weight'].reshape_as(m.weight))
            packed[name] = {k: res[k].cpu() for k in ('codes', 'scale', 'zero')}
        report['seconds']['weights'] = time.perf_counter() - started
    generator = torch.Generator(device=device).manual_seed(cfg.calib_seed + 1)
    any_act = False
    for name in names:
        act = None
        la = cfg.layer_act(name)
        if la['act_bits'] is not None:
            act = core.ActQuant(la['act_bits'], la['act_symmetric'], la['act_time_bins'], timer, cfg.reservoir,
                                generator).to(device)
            any_act = True
        _replace(net, name, QuantLayer(modules[name], act))
    model = QuantizedUNet(net, cfg, names, packed, timer, report)
    if any_act:
        started = time.perf_counter()
        model.act_mode('observe')
        for i in range(0, len(noise), cfg.calib_batch):
            euler(model.velocity, noise[i:i + cfg.calib_batch].to(device), steps)
        for name, layer in model.layers().items():
            if layer.act is not None:
                la = cfg.layer_act(name)
                report['activations'][name] = layer.act.finish(la['act_range'], la['act_percentile'])
        report['seconds']['activations'] = time.perf_counter() - started
    return model.eval()


def load(fp_net, path, device='cuda'):
    from .packing import load as _load
    return _load(fp_net, path, device)
