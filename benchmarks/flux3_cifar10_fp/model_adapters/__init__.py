"""Model registry and adapter factory; importing does not import torch or Diffusers."""
from .specs import load_spec, model_names


def make_adapter(config, workdir, lock):
    kind = config['model']['adapter']
    if kind == 'flux3_modular':
        from .flux3 import Flux3Adapter
        return Flux3Adapter(config, workdir, lock)
    if kind == 'diffusers':
        from .standard import StandardAdapter
        return StandardAdapter(config, workdir, lock)
    raise ValueError(f'Unknown adapter: {kind}')
