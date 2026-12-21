"""Grouped weight and activation quantization for the torchcfm CIFAR-10 UNet. See quantization/README.md.

    from quantization import QuantConfig, build, load
    q = build(fp_net, QuantConfig.from_json('quantization/configs/w4a8.json'), 'cuda')
    v = q.velocity(x, t)          # the corrections' interface
"""
from .config import QuantConfig
from .model import QuantizedUNet, build, load

__all__ = ['QuantConfig', 'QuantizedUNet', 'build', 'load']
