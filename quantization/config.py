"""Quantizer configuration: one dataclass, JSON round trip, layer-scope presets.

Scope presets (which weight layers of the torchcfm UNet are quantized):
    convs        every Conv2d except the input stem and the output convolution (the stand-in's scope)
    convs+attn   convs plus the attention Conv1d layers (qkv, proj_out)
    all          convs+attn plus the time-embedding MLP and every ResBlock emb_layers Linear
The stem (fan-in 27) and the output convolution (it writes the velocity directly) stay FP in every preset.
`keep` names further layers that stay FP.
"""
from dataclasses import asdict, dataclass, field, fields
import json
from pathlib import Path

import torch

SCOPES = ('convs', 'convs+attn', 'all')
ALWAYS_FP = ('input_blocks.0.0', 'out.2')
OVERRIDE_KEYS = ('act_bits', 'act_time_bins', 'act_range', 'act_percentile', 'act_symmetric')


@dataclass
class QuantConfig:
    # weights
    weight_bits: int | None = 4             # None leaves weights FP
    group_size: int | None = 128            # None = one group per output channel
    weight_symmetric: bool = True
    weight_method: str = 'gptq'             # 'rtn' or 'gptq'
    weight_clip: str = 'mse'                # 'max' or 'mse' (grid search of the clipping range per group)
    clip_grid: int = 20                     # candidates between clip_min and 1.0 of the max range
    clip_min: float = 0.5
    gptq_damp: float = 0.01                 # fraction of mean(diag H) added to the diagonal
    gptq_block: int = 128
    gptq_act_order: bool = False            # with groups, act_order uses static groups (from the unrotated weights)
    # activations (inputs of the quantized weight layers)
    act_bits: int | None = 8                # None leaves activations FP
    act_symmetric: bool = False
    act_range: str = 'mse'                  # 'minmax', 'percentile' or 'mse'
    act_percentile: float = 99.99           # used by 'percentile' (and as the search start for 'mse')
    act_time_bins: int = 1                  # 1 = static ranges; >1 = one range per uniform time bin
    # layers
    scope: str = 'convs'
    keep: list = field(default_factory=list)
    layer_overrides: dict = field(default_factory=dict)
    # calibration (seeds are disjoint from the correction study's banks)
    calib_samples: int = 256
    calib_steps: int = 50
    calib_seed: int = 600
    calib_batch: int = 128                  # fixed, so the result does not depend on the caller's batch size
    reservoir: int = 2048                   # activation values sampled per layer, per time bin, per forward call

    def __post_init__(self):
        if self.scope not in SCOPES:
            raise ValueError(f'scope must be one of {SCOPES}')
        if self.weight_method not in ('rtn', 'gptq') or self.weight_clip not in ('max', 'mse'):
            raise ValueError('weight_method must be rtn|gptq and weight_clip max|mse')
        if self.act_range not in ('minmax', 'percentile', 'mse'):
            raise ValueError('act_range must be minmax|percentile|mse')
        if self.weight_bits is not None and not 2 <= self.weight_bits <= 8:
            raise ValueError('weight_bits must be in 2..8 or None')
        if self.act_bits is not None and not 2 <= self.act_bits <= 16:
            raise ValueError('act_bits must be in 2..16 or None')
        if self.act_time_bins < 1:
            raise ValueError('act_time_bins must be at least 1')
        self.keep = list(self.keep)
        self.layer_overrides = {str(k): dict(v) for k, v in self.layer_overrides.items()}
        for name, ov in self.layer_overrides.items():
            unknown = set(ov) - set(OVERRIDE_KEYS)
            if unknown:
                raise ValueError(f'layer_overrides[{name}] has unknown keys {sorted(unknown)}')
            if ov.get('act_bits') is not None and not 2 <= ov['act_bits'] <= 16:
                raise ValueError(f'layer_overrides[{name}] act_bits must be in 2..16 or None')
            if 'act_time_bins' in ov and ov['act_time_bins'] < 1:
                raise ValueError(f'layer_overrides[{name}] act_time_bins must be at least 1')
            if 'act_range' in ov and ov['act_range'] not in ('minmax', 'percentile', 'mse'):
                raise ValueError(f'layer_overrides[{name}] act_range must be minmax|percentile|mse')

    def layer_act(self, name):
        ov = self.layer_overrides.get(name, {})
        return {k: ov[k] if k in ov else getattr(self, k)
                for k in ('act_bits', 'act_symmetric', 'act_time_bins', 'act_range', 'act_percentile')}

    def to_json(self):
        return asdict(self)

    @classmethod
    def from_json(cls, value):
        if isinstance(value, (str, Path)):
            value = json.loads(Path(value).read_text())
        names = {f.name for f in fields(cls)}
        unknown = set(value) - names
        if unknown:
            raise ValueError(f'unknown config keys: {sorted(unknown)}')
        return cls(**value)

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_json(), indent=2))

    def label(self):
        w = 'W16' if self.weight_bits is None else f'W{self.weight_bits}'
        a = 'A16' if self.act_bits is None else f'A{self.act_bits}'
        g = 'ch' if self.group_size is None else f'g{self.group_size}'
        return f'{w}{a}-{self.weight_method}-{g}-{self.scope}'


def layer_kind(name, module):
    """Coarse role of a weight layer, used for scope and for reporting."""
    leaf = name.split('.')
    if isinstance(module, torch.nn.Linear):
        return 'time_embed' if leaf[0] == 'time_embed' else 'emb_layers'
    if isinstance(module, torch.nn.Conv1d):
        return 'attn_' + leaf[-1]
    for key in ('in_layers', 'out_layers', 'skip_connection'):
        if key in leaf:
            return key
    if leaf[-1] == 'op':
        return 'downsample'
    if leaf[-1] == 'conv':
        return 'upsample'
    return 'stem' if name == ALWAYS_FP[0] else 'output' if name == ALWAYS_FP[1] else 'conv'


def weight_layers(net):
    return [(n, m) for n, m in net.named_modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Conv1d, torch.nn.Linear))]


def selected(net, cfg):
    """Names of the layers the config quantizes, in module order."""
    out = []
    for name, module in weight_layers(net):
        if name in ALWAYS_FP or name in cfg.keep:
            continue
        kind = layer_kind(name, module)
        if isinstance(module, torch.nn.Conv2d) or (cfg.scope != 'convs' and kind.startswith('attn_')) \
                or (cfg.scope == 'all' and kind in ('time_embed', 'emb_layers')):
            out.append(name)
    unknown = set(cfg.keep) - {n for n, _ in weight_layers(net)}
    if unknown:
        raise ValueError(f'keep names layers that do not exist: {sorted(unknown)}')
    unknown_ov = set(cfg.layer_overrides) - set(out)
    if unknown_ov:
        raise ValueError(f'layer_overrides names layers that are not quantized: {sorted(unknown_ov)}')
    return out
