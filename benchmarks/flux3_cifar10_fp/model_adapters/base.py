"""Adapters own pipeline differences; the runner only calls this image-level API."""
from collections import Counter
from .hooks import Hooks


class ImageAdapter:
    def __init__(self, config, workdir, lock):
        self.config = config
        self.spec = config['model']
        self.workdir = workdir
        self.lock = lock
        self.pipeline = None
        self.hooks = Hooks(config, workdir, lock)
        self.extension_metadata = {}

    def load_overrides(self):
        values = self.hooks.call('load_overrides') or {}
        if not isinstance(values, dict):
            raise TypeError('load_overrides must return a dict of pipeline components')
        reserved = {'dtype', 'torch_dtype', 'revision', 'pretrained_model_name_or_path', 'device_map', 'variant'}
        if reserved & values.keys():
            raise ValueError('Use the frozen model profile for loading settings; hooks inject components only')
        return values

    def finish_load(self, pipeline):
        self.pipeline = pipeline
        self.extension_metadata = self.hooks.call('after_load', self) or {}
        if self.spec['placement'] == 'model_cpu_offload':
            pipeline.enable_model_cpu_offload()
        else:
            pipeline.to('cuda')

    def get_backbone(self):
        return getattr(self.pipeline, self.spec['backbone'])

    def replace_backbone(self, backbone):
        if hasattr(self.pipeline, 'update_components'):
            self.pipeline.update_components(**{self.spec['backbone']: backbone})
        else:
            self.pipeline.register_modules(**{self.spec['backbone']: backbone})

    def metadata(self):
        backbone = self.get_backbone()
        return {'pipeline_class': type(self.pipeline).__name__, 'backbone_class': type(backbone).__name__,
                'backbone_parameter_dtypes': dict(Counter(str(p.dtype) for p in backbone.parameters())),
                'scheduler_class': type(self.pipeline.scheduler).__name__,
                'scheduler_config': dict(self.pipeline.scheduler.config),
                'placement': self.spec['placement'], 'extension': self.extension_metadata}

    def image_kwargs(self, prompt, seed):
        import torch
        values = dict(self.spec['generation_kwargs'])
        values.update(prompt=prompt, height=self.config['size'], width=self.config['size'],
                      num_inference_steps=self.config['steps'], num_images_per_prompt=1,
                      generator=torch.Generator(device='cpu').manual_seed(seed))
        if self.spec['guidance_scale'] is not None:
            values['guidance_scale'] = self.spec['guidance_scale']
        return values

    def generate(self, prompt, seed):
        raise NotImplementedError

    def load(self):
        raise NotImplementedError
