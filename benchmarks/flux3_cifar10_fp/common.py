"""Small dependency-free utilities; expensive ML packages are imported by stages."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')
PROMPTS = [f'A photograph of {"an" if c[0] in "aeiou" else "a"} {c}.' for c in CLASSES]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def ensure_same(path, value):
    path = Path(path)
    if path.exists() and read_json(path) != value:
        raise ValueError(f'{path} differs from the requested configuration. Use a new workdir.')
    write_json(path, value)


def plan(samples_per_class=500, size=None, steps=None, seed_offset=0,
         model='flux3-klein', model_config=None, placement=None,
         extension=None, extension_options=None, label='full_precision'):
    from model_adapters import load_spec
    from model_adapters.hooks import extension_spec
    spec = load_spec(model, model_config)
    if placement:
        spec['placement'] = placement
        if placement not in ('cuda', 'model_cpu_offload'):
            raise ValueError('Unsupported placement')
        if spec['adapter'] == 'flux3_modular' and placement != 'cuda':
            raise ValueError('FLUX.3 modular CPU offload needs a dedicated adapter implementation')
    size = spec['default_size'] if size is None else size
    steps = spec['default_steps'] if steps is None else steps
    low, high = spec['step_range']
    if samples_per_class < 1 or size < 16 or size % spec['size_multiple'] or not low <= steps <= high:
        raise ValueError(f"Need positive samples, resolution divisible by {spec['size_multiple']}, and {low}–{high} steps.")
    if seed_offset < 0 or seed_offset + 10 * samples_per_class >= 2**63:
        raise ValueError('Seeds must fit in a nonnegative signed 64-bit integer.')
    hook = extension_spec(extension, extension_options)
    if hook and label == 'full_precision':
        raise ValueError('Give an extension experiment its own --label; baseline must remain explicit')
    return {'schema': 2, 'model': spec, 'model_id': spec['repo_id'],
            'experiment': {'label': label, 'extension': hook},
            'samples_per_class': samples_per_class, 'size': size, 'steps': steps,
            'seed_offset': seed_offset, 'precision': spec['precision_label'] if hook is None else 'Custom extension; see adapter_metadata.json',
            'prompts': PROMPTS, 'classes': list(CLASSES),
            'resize': 'Pillow RGB bicubic with reducing_gap=None -> 32x32 PNG',
            'reference': 'CIFAR-10 test, all 10000 native 32x32 images'}


def implementation_hash():
    root = Path(__file__).parent
    files = [root / name for name in ('benchmark.py', 'common.py')]
    files += sorted((root / 'model_adapters').rglob('*.py'))
    return digest({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def run_identity(workdir, config):
    root = Path(workdir)
    return {'plan_hash': digest(config), 'caption_hash': digest(read_json(root / 'captions.json')),
            'model_lock_hash': digest(read_json(root / 'model_lock.json')),
            'implementation_hash': implementation_hash()}


def samples(config):
    n = config['samples_per_class']
    for c, name in enumerate(config['classes']):
        for i in range(n):
            seed = config['seed_offset'] + c * n + i
            yield {'id': f'{c:02d}_{i:06d}', 'class_id': c, 'class_name': name,
                   'seed': seed, 'filename': f'{c:02d}_{i:06d}.png'}


def completed_records(workdir, config, require_complete=False):
    """Only a record AND both image files count as completed; orphan files are rerun."""
    root = Path(workdir)
    records = []
    for sample in samples(config):
        record_path = root / 'records' / f"{sample['id']}.json"
        if not record_path.exists():
            if require_complete:
                raise ValueError(f"Missing record {sample['id']}; resume generate first.")
            continue
        record = read_json(record_path)
        if record.get('sample') != sample or record.get('plan_hash') != digest(config):
            raise ValueError(f'Incompatible sample record: {record_path}')
        if not all((root / folder / sample['filename']).is_file()
                   for folder in ('images_native', 'images_32')):
            if require_complete:
                raise ValueError(f"Missing image for {sample['id']}; resume generate first.")
            continue
        records.append(record)
    return records


def software():
    names = ('torch', 'torchvision', 'diffusers', 'transformers', 'accelerate',
             'huggingface-hub', 'clean-fid', 'numpy', 'scipy', 'Pillow', 'pyiqa', 'image-reward')
    versions = {}
    for name in names:
        try:
            dist = importlib.metadata.distribution(name)
            versions[name] = {'version': dist.version}
            direct = dist.read_text('direct_url.json')
            if direct:
                versions[name]['direct_url'] = json.loads(direct)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {'python': sys.version, 'platform': platform.platform(), 'packages': versions}
