"""Clean-FID real-test FID/KID and k=5 coverage, matched to the team evaluator."""
import csv
from pathlib import Path

from core import batches, digest, file_hash, implementation_hash, read, validate_record, write


def coverage(fake, real, device, k=5, chunk=512):
    import torch
    real = torch.as_tensor(real, dtype=torch.float32, device=device)
    fake = torch.as_tensor(fake, dtype=torch.float32, device=device)
    covered = 0
    # Same definition as corrections.standins.evaluation.coverage, with smaller chunks.
    for part in real.split(chunk):
        radius = torch.cdist(part, real).kthvalue(k + 1, dim=1).values
        nearest = torch.cdist(part, fake).min(dim=1).values
        covered += int((nearest < radius).sum())
    return covered / len(real)


def validate_outputs(root, plan):
    from baseline import real_manifest
    identity = read(root / 'generation_identity.json')
    if identity['plan_hash'] != digest(plan) or identity['implementation_hash'] != implementation_hash():
        raise ValueError('Plan/source changed since generation')
    if file_hash(root / 'checkpoint.pt') != identity['model']['checkpoint_sha256']:
        raise ValueError('Checkpoint changed')
    if file_hash(root / 'noise_bank.pt') != identity['noise_sha256']:
        raise ValueError('Noise bank changed')
    if real_manifest(root / 'real_test_32')['hash'] != identity['reference_hash']:
        raise ValueError('Reference changed')
    records = []
    for start, end in batches(plan['samples'], plan['batch_size']):
        record = read(root / 'records' / f'{start:06d}.json')
        validate_record(root, record, identity, start, end)
        records.append(record)
    expected = {f'{i:06d}.png' for i in range(plan['samples'])}
    if {p.name for p in (root / 'images').glob('*.png')} != expected:
        raise ValueError('Missing or extra generated PNGs')
    from PIL import Image
    for path in (root / 'images').glob('*.png'):
        with Image.open(path) as image:
            if image.mode != 'RGB' or image.size != (32, 32):
                raise ValueError(f'Invalid image shape: {path}')
            image.verify()
    summary = read(root / 'generation_summary.json')
    if summary['identity'] != identity or summary['generated_count'] != plan['samples']:
        raise ValueError('Incomplete/incompatible generation summary; rerun generate to verify completion')
    return summary


def features(folder, device, model):
    from cleanfid import fid
    return fid.get_files_features(sorted(str(p) for p in Path(folder).glob('*.png')),
           model=model, num_workers=0, batch_size=64, device=device, mode='clean', verbose=True)


def evaluate(root, plan, device):
    import numpy as np
    import torch
    from cleanfid import fid
    from baseline import environment
    root = Path(root)
    summary = validate_outputs(root, plan)
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('Metrics requested CUDA but no GPU is available')
    device = torch.device(device)
    model = fid.build_feature_extractor('clean', device, use_dataparallel=False)
    fake = features(root / 'images', device, model)
    real = features(root / 'real_test_32', device, model)
    np.save(root / 'generated_features.npy', fake)
    np.save(root / 'real_features.npy', real)
    np.random.seed(0)
    metrics = dict(FID=float(fid.frechet_distance(fake.mean(0), np.cov(fake, rowvar=False),
                                                real.mean(0), np.cov(real, rowvar=False))),
                   KID=float(fid.kernel_distance(fake, real)), coverage=coverage(fake, real, device),
                   coverage_k=5, KID_subsets=100, KID_max_subset_size=1000, KID_numpy_seed=0,
                   metric_mode='Clean-FID clean / InceptionV3',
                   generated_count=plan['samples'], reference_count=len(real),
                   reference=plan['reference'], preprocessing=plan['preprocessing'],
                   plan_hash=digest(plan), checkpoint_sha256=summary['identity']['model']['checkpoint_sha256'],
                   sampler_seconds_per_image_mean=summary['sampler_seconds_per_image_mean'],
                   timed_sampler_GPU_hours=summary['timed_sampler_GPU_hours'],
                   peak_allocated_GiB=summary['peak_allocated_GiB'],
                   peak_reserved_GiB=summary['peak_reserved_GiB'],
                   metric_environment=environment(gpu=device.type == 'cuda'))
    metrics['KID_x1000'] = metrics['KID'] * 1000
    if plan['samples'] < 5000:
        metrics['warning'] = 'Smoke-test sample count; do not interpret as final quality results.'
    row = dict(Model=f'TorchCFM {plan["model"].upper()} UNet', Method='full_precision', Precision=plan['precision'],
               N=plan['samples'], Steps=plan['steps'], FID_real=metrics['FID'], KID_x1000_real=metrics['KID_x1000'],
               Coverage_real=metrics['coverage'], sampler_seconds_per_image_mean=metrics['sampler_seconds_per_image_mean'],
               peak_allocated_GiB=metrics['peak_allocated_GiB'])
    if (root / 'latency.json').exists():
        latency = read(root / 'latency.json')
        if latency['identity'] != summary['identity']:
            raise ValueError('Latency measurement belongs to another generation identity')
        metrics['latency'] = latency
        row['batch1_sampler_seconds_median'] = latency['batches']['1']['median_seconds_per_image']
    write(root / 'distribution_metrics.json', metrics)
    write(root / 'metrics.json', dict(table_row=row, distribution=metrics, plan=plan))
    with (root / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    def cell(value):
        return f'{value:.4f}' if isinstance(value, float) else str(value)
    table = '| ' + ' | '.join(row) + ' |\n| ' + ' | '.join('---' for _ in row) + ' |\n'
    table += '| ' + ' | '.join(cell(v) for v in row.values()) + ' |\n\n'
    table += ('Reference: all 10000 real CIFAR-10 test images; generated images are native 32x32 RGB. '
              'KID is multiplied by 1000. Coverage uses k=5. Timing is warm FP32 Euler sampling, '
              'excluding transfers, loading, PNG saving and metrics; batch size is recorded in plan.json. '
              'This protocol matches the team correction study, not the upstream training-reference FID protocol. '
              'Metrics are point estimates from one noise bank, not confidence intervals.\n')
    if plan['samples'] < 5000:
        table += '\nSmoke test only: fewer than 5000 generated images.\n'
    (root / 'results.md').write_text(table)
    print(table)
