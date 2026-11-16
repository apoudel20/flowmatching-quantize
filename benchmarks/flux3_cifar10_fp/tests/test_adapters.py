"""Model selection and pipeline dispatch without importing/downloading ML models."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import captions
from common import plan, read_json, write_json
from model_adapters import load_spec, make_adapter, model_names
from model_adapters.hooks import extension_spec


class FakeGenerator:
    def __init__(self, device):
        self.device = device

    def manual_seed(self, seed):
        self.seed = seed
        return self


class FakePipeline:
    def __init__(self):
        self.placements = []
        self.calls = []
        self.transformer = types.SimpleNamespace(parameters=lambda: [])
        self.scheduler = types.SimpleNamespace(config={'kind': 'native'})

    @classmethod
    def from_pretrained(cls, repo, **kwargs):
        obj = cls()
        obj.load_args = (repo, kwargs)
        return obj

    def to(self, device):
        self.placements.append(device)

    def enable_model_cpu_offload(self):
        self.placements.append('model_cpu_offload')

    def register_modules(self, **kwargs):
        self.__dict__.update(kwargs)

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return types.SimpleNamespace(images=['PIL contract placeholder'])


class FakeModular(FakePipeline):
    def __init__(self, blocks=None, pretrained_model_name_or_path=None, revision=None):
        super().__init__()
        self.blocks = blocks or types.SimpleNamespace(sub_blocks={'prompt_upsampler': 'pup-block'})
        self.pretrained_component_names = ['prompt_upsampler'] if blocks == 'pup-block' else ['transformer', 'vae']
        self.parent_revision = revision

    def load_components(self, names=None, **kwargs):
        self.loaded_names = names
        self.loaded_kwargs = kwargs

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return ['PIL contract placeholder']


class AdapterTests(unittest.TestCase):
    def test_every_profile_has_balanced_shared_plan(self):
        for name in model_names():
            config = plan(2, model=name)
            self.assertEqual(config['model']['name'], name)
            self.assertEqual(config['samples_per_class'], 2)
            self.assertEqual(len(config['prompts']), 10)
        self.assertEqual(plan(model='flux1-dev')['steps'], 50)
        self.assertEqual(plan(model='flux3-klein')['steps'], 16)
        self.assertEqual(plan(model='sana')['steps'], 20)
        self.assertEqual(plan(model='pixart-alpha')['model']['dtype'], 'float16')

    def test_model_specific_step_validation(self):
        self.assertEqual(plan(model='flux1-dev', steps=50)['steps'], 50)
        with self.assertRaises(ValueError):
            plan(model='flux3-klein', steps=50)
        with self.assertRaises(ValueError):
            plan(model='sana', size=1008)

    def test_custom_profile_can_swap_checkpoint_without_runner_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            profile = load_spec('sana')
            profile['name'] = 'my-sana-checkpoint'
            profile['repo_id'] = 'my-organization/my-checkpoint'
            path = Path(temp) / 'model.json'
            write_json(path, profile)
            self.assertEqual(plan(model_config=path)['model_id'], profile['repo_id'])

    def test_raw_caption_stage_does_not_load_gpu_or_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = plan(1, model='pixart-sigma')
            write_json(root / 'plan.json', config)
            with patch('benchmark.require_cuda', side_effect=AssertionError('GPU must not be used')):
                with redirect_stdout(io.StringIO()):
                    captions(types.SimpleNamespace(workdir=root))
            rows = read_json(root / 'captions.json')
            self.assertEqual([r['caption'] for r in rows], config['prompts'])

    def test_standard_adapter_preserves_model_settings(self):
        torch = types.SimpleNamespace(bfloat16='BF16', float16='FP16', Generator=FakeGenerator)
        diffusers = types.SimpleNamespace(FluxPipeline=FakePipeline, SanaPipeline=FakePipeline,
                                         PixArtAlphaPipeline=FakePipeline, PixArtSigmaPipeline=FakePipeline)
        with patch.dict(sys.modules, {'torch': torch, 'diffusers': diffusers}):
            for name in ('flux1-dev', 'sana', 'pixart-alpha', 'pixart-sigma'):
                config = plan(1, model=name)
                adapter = make_adapter(config, Path('/tmp/unused'), {'model_revision': 'pinned-sha'})
                adapter.load()
                self.assertEqual(adapter.generate('test caption', 17), 'PIL contract placeholder')
                call = adapter.pipeline.calls[-1]
                self.assertEqual(call['num_inference_steps'], config['steps'])
                self.assertEqual(call['guidance_scale'], config['model']['guidance_scale'])
                self.assertEqual(call['generator'].seed, 17)
                self.assertEqual(adapter.pipeline.load_args[1]['revision'], 'pinned-sha')
                self.assertEqual(adapter.pipeline.placements, [config['model']['placement']])
                replacement = object()
                adapter.replace_backbone(replacement)
                self.assertIs(adapter.get_backbone(), replacement)

    def test_modular_adapter_pins_components_and_uses_its_output_contract(self):
        torch = types.SimpleNamespace(bfloat16='BF16', float32='FP32', Generator=FakeGenerator)
        diffusers = types.SimpleNamespace(ModularPipeline=FakeModular)
        config = plan(1, model='flux3-klein')
        lock = {'model_revision': 'parent-sha', 'components': {
            'transformer': {'repo': 'parent', 'revision': 'parent-sha'},
            'vae': {'repo': 'parent', 'revision': 'parent-sha'}}}
        with patch.dict(sys.modules, {'torch': torch, 'diffusers': diffusers}):
            adapter = make_adapter(config, '/tmp/unused', lock)
            adapter.load()
            self.assertEqual(adapter.pipeline.parent_revision, 'parent-sha')
            self.assertEqual(adapter.pipeline.loaded_kwargs['revision']['transformer'], 'parent-sha')
            self.assertEqual(adapter.pipeline.loaded_kwargs['dtype']['vae'], 'FP32')
            self.assertEqual(adapter.generate('cat', 12), 'PIL contract placeholder')
            self.assertEqual(adapter.pipeline.calls[-1]['output'], 'images')
            self.assertNotIn('guidance_scale', adapter.pipeline.calls[-1])

    def test_extension_requires_own_label_and_is_fingerprinted(self):
        with self.assertRaises(ValueError):
            plan(extension='extensions.identity')
        cfg = plan(extension='extensions.identity', label='identity_control')
        self.assertEqual(len(cfg['experiment']['extension']['source_sha256']), 64)
        self.assertEqual(extension_spec('extensions.identity'), cfg['experiment']['extension'])

    def test_identity_hooks_preserve_generation(self):
        torch = types.SimpleNamespace(bfloat16='BF16', Generator=FakeGenerator)
        with patch.dict(sys.modules, {'torch': torch, 'diffusers': types.SimpleNamespace(SanaPipeline=FakePipeline)}):
            cfg = plan(1, model='sana', extension='extensions.identity', label='identity_control')
            adapter = make_adapter(cfg, '/tmp/unused', {'model_revision': 'fixed'})
            adapter.load()
            self.assertFalse(adapter.extension_metadata['quantized'])
            self.assertEqual(adapter.generate('cat', 42), 'PIL contract placeholder')


if __name__ == '__main__':
    unittest.main()
