#!/usr/bin/env python3
"""FP32 TorchCFM CIFAR-10 baseline: init, prepare, preflight, generate, timing, metrics."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import sys
import time
from urllib.request import urlretrieve

from core import (batches, digest, euler, file_hash, implementation_hash, read,
                  require_same, run_lock, validate_record, write)

ARCHITECTURE = dict(dim=[3, 32, 32], num_res_blocks=2, num_channels=128,
                    channel_mult=[1, 2, 2, 2], num_heads=4, num_head_channels=64,
                    attention_resolutions='16', dropout=0.1)
RELEASE = 'https://github.com/atong01/conditional-flow-matching/releases/download/1.0.4/'
CHECKPOINTS = {'icfm': 'cfm_cifar10_weights_step_400000.pt',
               'otcfm': 'otcfm_cifar10_weights_step_400000.pt'}


def environment(gpu=False):
    packages = {}
    for name in ('torch', 'torchvision', 'torchcfm', 'clean-fid', 'numpy', 'scipy', 'Pillow'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = dict(python=sys.version, platform=platform.platform(), packages=packages)
    if gpu:
        import torch
        result.update(gpu=torch.cuda.get_device_name(0), cuda_build=torch.version.cuda,
                      cuda_capability=list(torch.cuda.get_device_capability(0)))
    return result


def configure_cuda():
    # Set before importing torch/initializing CUDA. No autocast, AMP, TF32, or quantization.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for generation/timing. Submit an A100 job.')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    return torch


def init(args):
    if args.samples < 2 or args.steps < 1 or args.batch_size < 1:
        raise ValueError('Need samples >= 2, steps >= 1, batch-size >= 1')
    plan = dict(schema=1, model=args.model, precision='FP32 (TF32 disabled)',
                architecture=ARCHITECTURE, checkpoint_url=RELEASE + CHECKPOINTS[args.model],
                samples=args.samples, steps=args.steps, batch_size=args.batch_size,
                noise_seed=args.seed, sampler='Euler: x += v(x, k/K)/K',
                preprocessing='clamp [-1,1]; (x*127.5+127.5).round().uint8; RGB 32x32 PNG',
                reference='CIFAR-10 test, 10000 RGB 32x32 PNGs',
                checkpoint_sha256_expected=args.checkpoint_sha256)
    require_same(args.workdir / 'plan.json', plan)
    print(f'Initialized {args.samples} images: {args.workdir}')


def real_manifest(folder):
    from PIL import Image
    files = sorted(Path(folder).glob('*.png'))
    if len(files) != 10000:
        raise ValueError(f'Expected exactly 10000 test PNGs in {folder}; found {len(files)}')
    hashes = {}
    for path in files:
        with Image.open(path) as image:
            if image.mode != 'RGB' or image.size != (32, 32):
                raise ValueError(f'Expected RGB 32x32: {path}')
            image.verify()
        hashes[path.name] = file_hash(path)
    return dict(count=10000, files=hashes, hash=digest(hashes))


def prepare(args, plan):
    import torch
    root = args.workdir
    if (root / 'generation_identity.json').exists():
        raise ValueError('Generation already started. Do not rerun preparation; resume generate.')
    checkpoint = root / 'checkpoint.pt'
    if not checkpoint.exists():
        temp = root / 'checkpoint.pt.tmp'
        if args.checkpoint:
            shutil.copyfile(args.checkpoint, temp)
        else:
            print(f'Downloading {plan["checkpoint_url"]}', flush=True)
            urlretrieve(plan['checkpoint_url'], temp)
        os.replace(temp, checkpoint)
    sha = file_hash(checkpoint)
    if plan['checkpoint_sha256_expected'] and sha != plan['checkpoint_sha256_expected']:
        raise ValueError('Checkpoint SHA256 does not match the team-provided hash')
    require_same(root / 'model_lock.json', dict(checkpoint_sha256=sha, weights='ema_model',
                 architecture=plan['architecture'], source_url=plan['checkpoint_url'], model=plan['model']))
    real = root / 'real_test_32'
    if not real.exists():
        temp = root / 'real_test_32.preparing'
        if temp.exists():
            shutil.rmtree(temp)
        temp.mkdir()
        if args.real_dir:
            source = Path(args.real_dir).resolve()
            real_manifest(source)
            for i, path in enumerate(sorted(source.glob('*.png'))):
                shutil.copyfile(path, temp / f'{i:05d}.png')
        else:
            from torchvision.datasets import CIFAR10
            dataset = CIFAR10(str(root / 'cache' / 'cifar10'), train=False, download=True)
            for i in range(len(dataset)):
                dataset[i][0].convert('RGB').save(temp / f'{i:05d}.png')
        os.replace(temp, real)
    require_same(root / 'reference_manifest.json', real_manifest(real))
    noise_path = root / 'noise_bank.pt'
    if not noise_path.exists():
        noise = torch.randn(plan['samples'], 3, 32, 32,
                            generator=torch.Generator().manual_seed(plan['noise_seed']))
        torch.save(noise, root / 'noise_bank.pt.tmp')
        os.replace(root / 'noise_bank.pt.tmp', noise_path)
    noise = torch.load(noise_path, map_location='cpu', weights_only=True)
    if noise.shape != (plan['samples'], 3, 32, 32) or noise.dtype != torch.float32:
        raise ValueError('Invalid saved noise bank')
    require_same(root / 'noise_manifest.json', dict(sha256=file_hash(noise_path),
                 seed=plan['noise_seed'], shape=list(noise.shape), generation_environment=environment()))
    print(f'Prepared checkpoint SHA256={sha}; 10000 real images; saved noise bank.', flush=True)


def load_model(root):
    import torch
    from torchcfm.models.unet.unet import UNetModelWrapper
    model = UNetModelWrapper(**ARCHITECTURE)
    state = torch.load(root / 'checkpoint.pt', map_location='cpu', weights_only=True)['ema_model']
    model.load_state_dict({key.removeprefix('module.'): value for key, value in state.items()}, strict=True)
    return model.float().to('cuda').eval().requires_grad_(False)


def load_prepared(root, plan):
    for name in ('model_lock.json', 'reference_manifest.json', 'noise_manifest.json'):
        if not (root / name).exists():
            raise ValueError('Run prepare successfully first')
    if file_hash(root / 'checkpoint.pt') != read(root / 'model_lock.json')['checkpoint_sha256']:
        raise ValueError('Checkpoint changed after prepare')
    if file_hash(root / 'noise_bank.pt') != read(root / 'noise_manifest.json')['sha256']:
        raise ValueError('Saved noise bank changed after prepare')
    return dict(plan_hash=digest(plan), model=read(root / 'model_lock.json'),
                reference_hash=read(root / 'reference_manifest.json')['hash'],
                noise_sha256=read(root / 'noise_manifest.json')['sha256'],
                implementation_hash=implementation_hash(), environment=environment(gpu=True))


def velocity(model):
    import torch
    def call(x, t):
        return model(torch.full((x.shape[0],), float(t), device=x.device, dtype=x.dtype), x)
    return call


def preflight(args, plan):
    torch = configure_cuda()
    identity = load_prepared(args.workdir, plan)
    model = load_model(args.workdir)
    with torch.no_grad():
        output = velocity(model)(torch.zeros(1, 3, 32, 32, device='cuda'), 0.5)
    if not torch.isfinite(output).all() or output.shape != (1, 3, 32, 32):
        raise ValueError('Invalid model output')
    print(json.dumps(dict(environment=identity['environment'], checkpoint=identity['model'],
                         parameters=sum(p.numel() for p in model.parameters()),
                         parameter_dtypes=sorted({str(p.dtype) for p in model.parameters()})), indent=2))


def generate(args, plan):
    from PIL import Image
    torch = configure_cuda()
    root = args.workdir
    identity = load_prepared(root, plan)
    require_same(root / 'generation_identity.json', identity)
    require_same(root / 'generation_environment.json', identity['environment'])
    if real_manifest(root / 'real_test_32')['hash'] != identity['reference_hash']:
        raise ValueError('Real reference images changed')
    noise = torch.load(root / 'noise_bank.pt', map_location='cpu', weights_only=True)
    records = []
    missing = []
    for start, end in batches(plan['samples'], plan['batch_size']):
        path = root / 'records' / f'{start:06d}.json'
        if path.exists():
            record = read(path)
            validate_record(root, record, identity, start, end)
            records.append(record)
        else:
            missing.append((start, end))
    if missing:
        model = load_model(root)
        v = velocity(model)
        for name in ('images', 'endpoints', 'records'):
            (root / name).mkdir(exist_ok=True)
        with torch.no_grad():
            euler(v, noise[:min(plan['batch_size'], len(noise))].to('cuda'), plan['steps'])
            torch.cuda.synchronize()
            for start, end in missing:
                x0 = noise[start:end].to('cuda')
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                began = time.perf_counter()
                x = euler(v, x0, plan['steps'])
                torch.cuda.synchronize()
                seconds = time.perf_counter() - began
                allocated = torch.cuda.max_memory_allocated() / 2**30
                reserved = torch.cuda.max_memory_reserved() / 2**30
                if not torch.isfinite(x).all():
                    raise RuntimeError('Non-finite generated image')
                raw = x.cpu()
                pixels = (raw.clamp(-1, 1) * 127.5 + 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
                files = {}
                for index, image in enumerate(pixels, start):
                    path = root / 'images' / f'{index:06d}.png'
                    temp = path.with_suffix('.png.tmp')
                    Image.fromarray(image).save(temp, format='PNG')
                    os.replace(temp, path)
                    files[str(path.relative_to(root))] = file_hash(path)
                path = root / 'endpoints' / f'{start:06d}.pt'
                torch.save(raw, path.with_suffix('.pt.tmp'))
                os.replace(path.with_suffix('.pt.tmp'), path)
                files[str(path.relative_to(root))] = file_hash(path)
                record = dict(identity=identity, start=start, end=end, files=files, sampler_seconds=seconds,
                              peak_allocated_GiB=allocated, peak_reserved_GiB=reserved,
                              clipped_fraction=float((raw.abs() > 1).float().mean()))
                # Commit marker last: an interrupted batch is regenerated on resume.
                write(root / 'records' / f'{start:06d}.json', record)
                records.append(record)
                print(f'{end}/{plan["samples"]}: batch {start}:{end}; {seconds/(end-start):.4f} sampler s/image', flush=True)
                del x, x0, raw
    summary = dict(generated_count=sum(r['end'] - r['start'] for r in records),
                   sampler_seconds_per_image_mean=sum(r['sampler_seconds'] for r in records) / plan['samples'],
                   timed_sampler_GPU_hours=sum(r['sampler_seconds'] for r in records) / 3600,
                   peak_allocated_GiB=max(r['peak_allocated_GiB'] for r in records),
                   peak_reserved_GiB=max(r['peak_reserved_GiB'] for r in records), identity=identity,
                   timing_scope='FP32 batched Euler sampling; excludes loading, H2D, D2H, PNG saving, warmup, evaluation')
    write(root / 'generation_summary.json', summary)
    print('All planned samples generated and verified.', flush=True)


def timing(args, plan):
    torch = configure_cuda()
    identity = load_prepared(args.workdir, plan)
    if identity != read(args.workdir / 'generation_identity.json'):
        raise ValueError('Timing environment differs from generation')
    model = load_model(args.workdir)
    v = velocity(model)
    noise = torch.load(args.workdir / 'noise_bank.pt', map_location='cpu', weights_only=True)
    rows = {}
    with torch.no_grad():
        for batch in sorted({1, min(plan['batch_size'], len(noise))}):
            x0 = noise[:batch].to('cuda')
            euler(v, x0, plan['steps'])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            seconds = []
            for _ in range(args.repeats):
                began = time.perf_counter()
                output = euler(v, x0, plan['steps'])
                torch.cuda.synchronize()
                seconds.append(time.perf_counter() - began)
                del output
            rows[str(batch)] = dict(batch_size=batch, median_batch_seconds=statistics.median(seconds),
                                   median_seconds_per_image=statistics.median(seconds)/batch,
                                   peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                                   peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30, repeats=args.repeats)
    write(args.workdir / 'latency.json', dict(batches=rows, identity=identity,
          scope='warm batched sampler; input already on GPU; excludes transfers, loading, image saving and evaluation'))
    print(json.dumps(rows, indent=2))


def status(args, plan):
    committed = 0
    for start, end in batches(plan['samples'], plan['batch_size']):
        path = args.workdir / 'records' / f'{start:06d}.json'
        if path.exists():
            record = read(path)
            if record.get('start') != start or record.get('end') != end:
                raise ValueError(f'Unexpected record: {path}')
            committed += end - start
    print(json.dumps(dict(planned=plan['samples'], committed=committed,
                          remaining=plan['samples'] - committed,
                          generation_summary=(args.workdir / 'generation_summary.json').exists(),
                          metrics=(args.workdir / 'distribution_metrics.json').exists(),
                          note='Read-only progress from commit records; generate/metrics verify file hashes.'), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['init', 'prepare', 'preflight', 'generate', 'timing', 'metrics', 'status'])
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--model', choices=CHECKPOINTS, default='icfm')
    parser.add_argument('--samples', type=int, default=5000)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=3000)
    parser.add_argument('--checkpoint-sha256', help='Expected SHA256 supplied by team; recommended')
    parser.add_argument('--checkpoint', type=Path, help='Local checkpoint for prepare, otherwise download official release')
    parser.add_argument('--real-dir', type=Path, help='Existing CIFAR-10 test PNG directory to copy at prepare')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda', help='Metrics only')
    parser.add_argument('--repeats', type=int, default=7, help='Timing repeats per batch size')
    args = parser.parse_args()
    args.workdir = args.workdir.resolve()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    if args.stage == 'status':
        status(args, read(args.workdir / 'plan.json'))
        return
    with run_lock(args.workdir):
        if args.stage == 'init':
            init(args)
        else:
            plan = read(args.workdir / 'plan.json')
            if args.stage == 'metrics':
                from evaluation import evaluate
                evaluate(args.workdir, plan, args.device)
            else:
                globals()[args.stage](args, plan)


if __name__ == '__main__':
    main()
