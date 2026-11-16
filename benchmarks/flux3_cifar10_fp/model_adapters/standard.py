"""Standard Diffusers pipelines: FLUX.1, Sana, PixArt, and compatible additions."""
from .base import ImageAdapter


class StandardAdapter(ImageAdapter):
    def load(self):
        import diffusers
        import torch
        cls = getattr(diffusers, self.spec['pipeline_class'])
        pipeline = cls.from_pretrained(self.spec['repo_id'], revision=self.lock['model_revision'],
                                       dtype=getattr(torch, self.spec['dtype']), **self.load_overrides())
        for name, dtype in self.spec['component_dtypes'].items():
            getattr(pipeline, name).to(dtype=getattr(torch, dtype))
        self.finish_load(pipeline)

    def generate(self, prompt, seed):
        self.hooks.call('before_sample', self, prompt, seed)
        return self.pipeline(**self.image_kwargs(prompt, seed)).images[0]
