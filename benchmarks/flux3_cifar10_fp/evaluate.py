"""Real-CIFAR distribution scores, optional native-resolution quality scores, and table exports."""
import csv
import gc
import json
from pathlib import Path
import statistics

from common import completed_records, digest, read_json, run_identity, software, write_json


def validate_run(workdir):
    workdir = Path(workdir)
    config = read_json(workdir / 'plan.json')
    records = completed_records(workdir, config, require_complete=True)
    identity = run_identity(workdir, config)
    if identity != read_json(workdir / 'generation_identity.json'):
        raise ValueError('Caption/model/config identity changed after generation')
    if any(r.get('identity') != identity for r in records):
        raise ValueError('Mixed generation identities in records')
    expected = {r['sample']['filename'] for r in records}
    for folder in ('images_native', 'images_32'):
        actual = {p.name for p in (workdir / folder).glob('*.png')}
        if actual != expected:
            raise ValueError(f'{folder} has extra or missing PNGs; keep one plan per workdir')
    real = workdir / 'real_test_32'
    if {p.name for p in real.glob('*.png')} != {f'{i:05d}.png' for i in range(10000)}:
        raise ValueError('Expected exactly 10000 real test PNGs; rerun prepare')
    from PIL import Image
    for folder, shape in [('images_32', (32, 32)), ('images_native', (config['size'],) * 2),
                          ('real_test_32', (32, 32))]:
        for path in (workdir / folder).glob('*.png'):
            with Image.open(path) as image:
                if image.mode != 'RGB' or image.size != shape:
                    raise ValueError(f'Incorrect image format/size: {path}')
                image.verify()
    return config, records


def export_results(workdir):
    workdir = Path(workdir)
    result = read_json(workdir / 'distribution_metrics.json') if (workdir / 'distribution_metrics.json').exists() else {}
    quality = read_json(workdir / 'quality_metrics.json') if (workdir / 'quality_metrics.json').exists() else {}
    config = read_json(workdir / 'plan.json')
    row = {'Model': config['model']['name'], 'Method': config['experiment']['label'],
           'Precision': config['precision'],
           'N': result.get('generated_count', quality.get('generated_count')),
           'FID_real': result.get('FID'), 'KID_x1000_real': result.get('KID_x1000'),
           'CLIP_cosine': quality.get('CLIP_cosine'), 'CLIP_IQA': quality.get('CLIP_IQA'),
           'ImageReward': quality.get('ImageReward'),
           'seconds_per_image_median': result.get('seconds_per_image_median'),
           'peak_allocated_GiB': result.get('peak_allocated_GiB')}
    write_json(workdir / 'metrics.json', {'table_row': row, 'distribution': result, 'quality': quality})
    with (workdir / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    def format_value(value):
        return '-' if value is None else f'{value:.4f}' if isinstance(value, float) else str(value)
    markdown = '| ' + ' | '.join(row) + ' |\n'
    markdown += '| ' + ' | '.join(['---'] * len(row)) + ' |\n'
    markdown += '| ' + ' | '.join(format_value(v) for v in row.values()) + ' |\n'
    markdown += '\nFID/KID reference: real CIFAR-10 test images. Generated images are downsampled to 32x32. '
    markdown += 'Quality scores use native outputs and the original class requests. '
    markdown += 'CLIP cosine is unscaled, unclamped similarity, not a 0–100 CLIPScore implementation. '
    markdown += 'Missing metrics are uncomputed. This is a custom class-prompted evaluation.\n'
    (workdir / 'results.md').write_text(markdown)
    print(markdown)


def distribution_metrics(workdir, device):
    import numpy as np
    import torch
    from cleanfid import fid
    workdir = Path(workdir)
    config, records = validate_run(workdir)
    kwargs = {'mode': 'clean', 'device': torch.device(device), 'batch_size': 64,
              'num_workers': 0, 'use_dataparallel': False}
    fake = str(workdir / 'images_32')
    real = str(workdir / 'real_test_32')
    fid_value = fid.compute_fid(fake, real, **kwargs)
    np.random.seed(0)
    kid_value = fid.compute_kid(fake, real, **kwargs)
    times = [r['seconds'] for r in records]
    result = {'FID': float(fid_value), 'KID': float(kid_value), 'KID_x1000': float(kid_value * 1000),
              'generated_count': len(records), 'reference_count': 10000,
              'reference': config['reference'], 'preprocessing': config['resize'],
              'metric_mode': 'clean-fid clean / InceptionV3', 'KID_numpy_seed': 0,
              'KID_subsets': 100, 'KID_max_subset_size': 1000,
              'seconds_per_image_median': statistics.median(times),
              'seconds_per_image_mean': statistics.mean(times),
              'estimated_generation_GPU_hours': sum(times) / 3600,
              'peak_allocated_GiB': max(r['peak_allocated_GiB'] for r in records),
              'peak_reserved_GiB': max(r['peak_reserved_GiB'] for r in records),
              'environment': software(), 'plan_hash': digest(config)}
    if len(records) < 5000:
        result['warning'] = 'Pilot-only sample count: do not interpret small FID differences as reliable.'
    write_json(workdir / 'distribution_metrics.json', result)
    export_results(workdir)


def quality_metrics(workdir, device):
    """Run in .venv-quality; keep ImageReward's Transformers 4 stack separate."""
    import numpy as np
    import torch
    from PIL import Image
    from huggingface_hub import HfApi
    from transformers import CLIPModel, CLIPProcessor
    workdir = Path(workdir)
    config, records = validate_run(workdir)
    prompts = config['prompts']
    checkpoint = 'openai/clip-vit-large-patch14'
    lock_path = workdir / 'quality_lock.json'
    if lock_path.exists():
        lock = read_json(lock_path)
    else:
        lock = {'CLIP_model': checkpoint, 'CLIP_revision': HfApi().model_info(checkpoint).sha}
        write_json(lock_path, lock)
    model = CLIPModel.from_pretrained(checkpoint, revision=lock['CLIP_revision']).to(device).eval()
    processor = CLIPProcessor.from_pretrained(checkpoint, revision=lock['CLIP_revision'])
    values = []
    with torch.inference_mode():
        for r in records:
            s = r['sample']
            with Image.open(workdir / 'images_native' / s['filename']) as image:
                inputs = processor(text=[prompts[s['class_id']]], images=image.convert('RGB'),
                                   return_tensors='pt', padding=True)
            outputs = model(**{k: v.to(device) for k, v in inputs.items()})
            a = torch.nn.functional.normalize(outputs.image_embeds, dim=-1)
            b = torch.nn.functional.normalize(outputs.text_embeds, dim=-1)
            values.append(float((a * b).sum().item()))
    clip_mean = float(np.mean(values))
    del outputs, inputs, model, processor
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    import pyiqa
    iqa = pyiqa.create_metric('clipiqa', device=device)
    with torch.inference_mode():
        iqas = [float(iqa(str(workdir / 'images_native' / r['sample']['filename'])).mean().item())
                for r in records]
    del iqa
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    import ImageReward as RM
    reward = RM.load('ImageReward-v1.0', device=device)
    with torch.inference_mode():
        rewards = [float(reward.score(prompts[r['sample']['class_id']],
                                      str(workdir / 'images_native' / r['sample']['filename'])))
                   for r in records]
    result = {'CLIP_cosine': clip_mean, 'CLIP_IQA': float(np.mean(iqas)),
              'ImageReward': float(np.mean(rewards)), 'generated_count': len(records),
              'prompt_target': 'original class request, not expanded caption',
              'input_resolution': 'native; each metric applies its own preprocessing',
              'CLIP_spec': lock, 'CLIP_IQA_spec': 'pyiqa clipiqa default configuration',
              'ImageReward_spec': 'ImageReward-v1.0 default weights',
              'environment': software(), 'plan_hash': digest(config),
              'comparability': 'Metric implementations/scales differ across papers; not a reproduction of screenshot scores.'}
    write_json(workdir / 'quality_metrics.json', result)
    export_results(workdir)
