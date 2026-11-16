#!/usr/bin/env python3
"""Resumable image-model -> CIFAR-10 evaluation with interchangeable model adapters. See README.md."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from common import (CLASSES, completed_records, digest, ensure_same,
                    plan, read_json, run_identity, samples, software, write_json)
from model_adapters import make_adapter, model_names


def require_cuda():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Use an allocated CUDA GPU node. Local MPS generation is not validated.')
    return torch


def preflight(args):
    report = software()
    report['nvidia_smi'] = shutil.which('nvidia-smi')
    if sys.platform == 'darwin':
        result = subprocess.run(['system_profiler', 'SPHardwareDataType', 'SPDisplaysDataType'],
                                capture_output=True, text=True)
        # Do not retain serial numbers, UUIDs, or provisioning identifiers.
        report['hardware'] = [line.strip() for line in result.stdout.splitlines()
                              if any(key in line for key in ('Model Name:', 'Chip:', 'Memory:',
                                                              'Chipset Model:', 'Metal Support:'))]
    try:
        import torch
        report['cuda_available'] = torch.cuda.is_available()
        report['mps_available'] = bool(hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report['gpu'] = props.name
            report['gpu_memory_GiB'] = props.total_memory / 2**30
            report['cuda_build'] = torch.version.cuda
    except ImportError:
        report['torch'] = 'not installed in this Python environment'
    report['recommendation'] = 'Use one A100 40GB for full generation; CPU supports preparation and metrics.'
    print(json.dumps(report, indent=2))
    if args.require_cuda:
        require_cuda()


def init(args):
    args.workdir.mkdir(parents=True, exist_ok=True)
    options = read_json(args.extension_options) if args.extension_options else None
    config = plan(args.samples_per_class, args.size, args.steps, args.seed_offset,
                  model=args.model or 'flux3-klein', model_config=args.model_config,
                  placement=args.placement, extension=args.extension,
                  extension_options=options, label=args.label)
    ensure_same(args.workdir / 'plan.json', config)
    print(f"Plan: {10 * args.samples_per_class} images -> {args.workdir}")


def configuration(args):
    value = read_json(args.workdir / 'plan.json')
    if value.get('schema') != 2:
        raise ValueError('This adapter-based version needs a new schema-2 run; preserve old runs separately.')
    return value


def prepare(args):
    """Resolve and freeze component revisions, fetch weights, export real test PNGs."""
    from model_adapters.pinning import resolve_lock, download_lock
    from torchvision.datasets import CIFAR10
    config = configuration(args)
    lock_path = args.workdir / 'model_lock.json'
    if lock_path.exists():
        lock = read_json(lock_path)
    else:
        lock = resolve_lock(config['model'])
        write_json(lock_path, lock)
    if lock['model_id'] != config['model_id']:
        raise ValueError('Plan and model lock disagree')
    download_lock(lock)
    dataset = CIFAR10(root=str(args.workdir / 'data'), train=False, download=True)
    real = args.workdir / 'real_test_32'
    real.mkdir(exist_ok=True)
    for i, (image, _) in enumerate(dataset):
        image.save(real / f'{i:05d}.png')
    write_json(args.workdir / 'reference.json', {'dataset': 'torchvision CIFAR10', 'split': 'test',
               'count': len(dataset), 'classes': dataset.classes, 'resolution': [32, 32]})
    print('Prepared pinned model components and real CIFAR-10 test images.')


def captions(args):
    config = configuration(args)
    path = args.workdir / 'captions.json'
    saved = read_json(path) if path.exists() else []
    for i, row in enumerate(saved):
        if row['class_id'] != i or row['request'] != config['prompts'][i]:
            raise ValueError('Cached captions mismatch the plan')
    if len(saved) == 10:
        print('All ten captions already cached.')
        return
    if config['model']['prompt_policy'] == 'raw':
        for i, request in enumerate(config['prompts']):
            if i >= len(saved):
                saved.append({'class_id': i, 'class_name': CLASSES[i], 'request': request, 'caption': request})
        write_json(path, saved)
        print('Saved original class requests; this model needs no prompt upsampler.')
        return
    from model_adapters.flux3 import load_upsampler
    torch = require_cuda()
    pipe = load_upsampler(config['model'], read_json(args.workdir / 'model_lock.json'))
    with torch.inference_mode():
        for i in range(len(saved), 10):
            caption = pipe(prompt=config['prompts'][i], output='prompt')
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError('Unexpected prompt upsampler output; expected a nonempty string')
            saved.append({'class_id': i, 'class_name': CLASSES[i],
                          'request': config['prompts'][i], 'caption': caption})
            write_json(path, saved)
            print(f'Cached caption {i + 1}/10', flush=True)
    write_json(args.workdir / 'caption_environment.json', software())


def save_png(image, path):
    temp = path.with_suffix('.tmp')
    image.save(temp, format='PNG')
    temp.replace(path)


def generate(args):
    from PIL import Image
    config = configuration(args)
    rows = read_json(args.workdir / 'captions.json')
    if len(rows) != 10 or [r['request'] for r in rows] != config['prompts']:
        raise ValueError('Run captions to completion before generation')
    lock = read_json(args.workdir / 'model_lock.json')
    # Capture content identities: changing a caption or component revision cannot silently resume.
    identity = run_identity(args.workdir, config)
    ensure_same(args.workdir / 'generation_identity.json', identity)
    done = {r['sample']['id'] for r in completed_records(args.workdir, config)}
    pending = [s for s in samples(config) if s['id'] not in done]
    if not pending:
        print('All planned images are complete.')
        return
    torch = require_cuda()
    if config['model']['dtype'] == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('This profile needs BF16 support; use the A100 partition.')
    environment = software()
    environment['gpu'] = torch.cuda.get_device_name(0)
    environment['cuda_build'] = torch.version.cuda
    # Resuming on another software/GPU stack changes measured behavior; require a separate run.
    ensure_same(args.workdir / 'generation_environment.json', environment)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter()
    adapter = make_adapter(config, args.workdir, lock)
    adapter.load()
    write_json(args.workdir / 'adapter_metadata.json', adapter.metadata())
    load_seconds = time.perf_counter() - started
    for folder in ('images_native', 'images_32', 'records', 'sessions'):
        (args.workdir / folder).mkdir(exist_ok=True)

    def one(caption, seed):
        return adapter.generate(caption, seed)

    session = {'load_seconds': load_seconds, 'warmup_images': 1, 'resuming_after': len(done),
               'timing_scope': 'caption -> text encoding -> sampling -> PIL image; excludes load, caption expansion and PNG saves'}
    write_json(args.workdir / 'sessions' / f'{time.time_ns()}.json', session)
    with torch.inference_mode():
        warmup = one(rows[0]['caption'], 2**62)
        del warmup
        torch.cuda.synchronize()
        for sample in pending:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            image = one(rows[sample['class_id']]['caption'], sample['seed'])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            record = {'sample': sample, 'plan_hash': digest(config),
                      'identity': identity, 'seconds': elapsed,
                      'peak_allocated_GiB': torch.cuda.max_memory_allocated() / 2**30,
                      'peak_reserved_GiB': torch.cuda.max_memory_reserved() / 2**30}
            image = image.convert('RGB')
            if image.size != (config['size'], config['size']):
                raise ValueError(f'Unexpected output size: {image.size}')
            save_png(image, args.workdir / 'images_native' / sample['filename'])
            small = image.resize((32, 32), Image.Resampling.BICUBIC, reducing_gap=None)
            save_png(small, args.workdir / 'images_32' / sample['filename'])
            # Commit record last: interrupted samples are regenerated with the same seed.
            write_json(args.workdir / 'records' / f"{sample['id']}.json", record)
            print(f"{len(done) + 1}/{10 * config['samples_per_class']}: {sample['id']} {elapsed:.2f}s", flush=True)
            done.add(sample['id'])
            del image, small


def metrics(args):
    from evaluate import distribution_metrics, quality_metrics
    if args.quality:
        quality_metrics(args.workdir, args.device)
    else:
        distribution_metrics(args.workdir, args.device)


def models(args):
    print('\n'.join(model_names()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['models', 'preflight', 'init', 'prepare', 'captions', 'generate', 'metrics'])
    parser.add_argument('--workdir', type=Path, default=Path('runs/pilot'))
    parser.add_argument('--samples-per-class', type=int, default=10, help='init only; default 100-image pilot')
    parser.add_argument('--size', type=int, help='init only; default from model profile')
    parser.add_argument('--steps', type=int, help='init only; default from model profile')
    parser.add_argument('--seed-offset', type=int, default=0, help='init only')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda', help='metrics only')
    parser.add_argument('--require-cuda', action='store_true', help='preflight only: fail if CUDA is unavailable')
    parser.add_argument('--quality', action='store_true', help='metrics only: optional native-resolution quality metrics')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--model', choices=model_names(), help='init only; default flux3-klein')
    selection.add_argument('--model-config', type=Path, help='init only: a custom JSON model profile')
    parser.add_argument('--placement', choices=['cuda', 'model_cpu_offload'], help='init only')
    parser.add_argument('--label', default='full_precision', help='init only: experiment name')
    parser.add_argument('--extension', help='init only: Python hook module, e.g. extensions.identity')
    parser.add_argument('--extension-options', type=Path, help='init only: JSON hook options')
    args = parser.parse_args()
    try:
        globals()[args.stage](args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
