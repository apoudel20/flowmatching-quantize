"""JSON model profiles: no ML imports, so plans can be created in an OOD terminal."""
from copy import deepcopy
import json
from pathlib import Path

CONFIGS = Path(__file__).parent / 'configs'


def model_names():
    return sorted(p.stem for p in CONFIGS.glob('*.json'))


def load_spec(name='flux3-klein', path=None):
    source = Path(path) if path else CONFIGS / f'{name}.json'
    spec = json.loads(source.read_text())
    required = {'name', 'repo_id', 'adapter', 'pipeline_class', 'dtype', 'default_size',
                'default_steps', 'guidance_scale', 'placement', 'prompt_policy', 'backbone',
                'component_dtypes', 'generation_kwargs', 'precision_label', 'size_multiple', 'step_range'}
    missing = required - set(spec)
    if missing:
        raise ValueError(f'Model profile lacks {sorted(missing)}')
    if spec['adapter'] not in ('diffusers', 'flux3_modular'):
        raise ValueError('Implement/register an adapter for this nonstandard pipeline')
    if spec['dtype'] not in ('bfloat16', 'float16', 'float32'):
        raise ValueError('Unsupported reference dtype')
    if spec['placement'] not in ('cuda', 'model_cpu_offload'):
        raise ValueError('Placement must be cuda or model_cpu_offload')
    if spec['adapter'] == 'flux3_modular' and spec['placement'] != 'cuda':
        raise ValueError('Modular FLUX.3 offload is not implemented in this adapter')
    if spec['prompt_policy'] not in ('raw', 'upsample'):
        raise ValueError('Unsupported prompt policy')
    if spec['prompt_policy'] == 'upsample' and spec['adapter'] != 'flux3_modular':
        raise ValueError('Prompt upsampling currently belongs to the FLUX.3 adapter')
    if not isinstance(spec['generation_kwargs'], dict):
        raise ValueError('generation_kwargs must be a JSON object')
    reserved = {'prompt', 'generator', 'height', 'width', 'num_images_per_prompt', 'num_inference_steps', 'guidance_scale', 'output'}
    if reserved & spec['generation_kwargs'].keys():
        raise ValueError('generation_kwargs cannot override shared sampling or output fields')
    return deepcopy(spec)
