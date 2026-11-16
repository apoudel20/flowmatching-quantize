"""FLUX.3 modular pipeline and separate prompt-upsample stage."""
from .base import ImageAdapter


def modular_stage(spec, lock, caption_stage=False):
    import torch
    from diffusers import ModularPipeline
    repo = spec['repo_id']
    template = ModularPipeline.from_pretrained(repo, revision=lock['model_revision'])
    blocks = template.blocks
    pup = blocks.sub_blocks.pop('prompt_upsampler')
    selected = pup if caption_stage else blocks
    pipeline = type(template)(blocks=selected, pretrained_model_name_or_path=repo,
                              revision=lock['model_revision'])
    dtypes = {'default': getattr(torch, spec['dtype'])}
    if not caption_stage:
        dtypes.update({name: getattr(torch, dtype) for name, dtype in spec['component_dtypes'].items()})
    names = pipeline.pretrained_component_names
    missing = set(names) - set(lock['components'])
    if missing:
        raise ValueError(f'Pinned manifest lacks components {missing}')
    load_kwargs = dict(dtype=dtypes,
        revision={name: lock['components'][name]['revision'] for name in names},
        pretrained_model_name_or_path={name: lock['components'][name]['repo'] for name in names})
    return pipeline, load_kwargs


def load_upsampler(spec, lock):
    pipeline, kwargs = modular_stage(spec, lock, True)
    pipeline.load_components(**kwargs)
    pipeline.to('cuda')
    return pipeline


class Flux3Adapter(ImageAdapter):
    def load(self):
        pipeline, kwargs = modular_stage(self.spec, self.lock)
        overrides = self.load_overrides()
        if overrides:
            if set(overrides) - set(pipeline.pretrained_component_names):
                raise ValueError('load_overrides must inject named pipeline components')
            pipeline.update_components(**overrides)
        pipeline.load_components(names=[n for n in pipeline.pretrained_component_names if n not in overrides], **kwargs)
        self.finish_load(pipeline)

    def generate(self, prompt, seed):
        self.hooks.call('before_sample', self, prompt, seed)
        return self.pipeline(**self.image_kwargs(prompt, seed), output='images')[0]
