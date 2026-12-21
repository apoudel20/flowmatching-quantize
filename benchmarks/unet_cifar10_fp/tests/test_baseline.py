"""Offline checks for the sampler, immutable plans, resume integrity, and Slurm safety."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import batches, euler, file_hash, read, require_same, validate_record


class BaselineTests(unittest.TestCase):
    def test_euler_uses_left_endpoint_time_and_noise_to_data_direction(self):
        times = []
        def v(x, t):
            times.append(t)
            return 2*x + t
        actual = euler(v, 1.0, 2)
        # x(0)=1 -> x(0.5)=2 -> x(1)=4.25
        self.assertEqual(actual, 4.25)
        self.assertEqual(times, [0.0, 0.5])
        with self.assertRaises(ValueError):
            euler(v, 1.0, 0)

    def test_init_is_immutable_and_does_not_require_ml_packages(self):
        with tempfile.TemporaryDirectory() as temp:
            cmd = [sys.executable, str(ROOT / 'baseline.py'), 'init', '--workdir', temp,
                   '--samples', '100', '--batch-size', '32']
            subprocess.run(cmd, check=True, capture_output=True)
            subprocess.run(cmd, check=True, capture_output=True)
            plan = read(Path(temp) / 'plan.json')
            self.assertEqual(plan['noise_seed'], 3000)
            self.assertEqual(plan['architecture']['num_channels'], 128)
            self.assertNotEqual(subprocess.run(cmd + ['--steps', '16'], capture_output=True).returncode, 0)

    def test_committed_batch_detects_missing_or_corrupt_images(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'images').mkdir()
            (root / 'endpoints').mkdir()
            paths = [root / 'images' / '000000.png', root / 'endpoints' / '000000.pt']
            for p in paths:
                p.write_bytes(b'committed output')
            record = dict(identity={'seed': 3000}, start=0, end=1,
                          files={str(p.relative_to(root)): file_hash(p) for p in paths})
            validate_record(root, record, {'seed': 3000}, 0, 1)
            paths[0].write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                validate_record(root, record, {'seed': 3000}, 0, 1)
            with self.assertRaises(ValueError):
                validate_record(root, record, {'seed': 3001}, 0, 1)

    def test_batch_partition_matches_saved_noise_indices(self):
        self.assertEqual(batches(5, 2), [(0, 2), (2, 4), (4, 5)])

    def test_submit_requires_config_and_rejects_flux_overlay(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            run = p / 'run'
            run.mkdir()
            (run / 'plan.json').write_text('{}')
            env = dict(os.environ, UNET_CONFIG_FILE=str(p / 'absent.env'))
            cmd = ['bash', str(ROOT / 'nyu' / 'submit.sh'), 'setup', str(run), '--parsable']
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Nothing submitted', result.stderr)
            config = p / 'cluster.env'
            config.write_text('export UNET_CONTAINER_IMAGE=/fake.sif\nexport UNET_OVERLAY=/scratch/user/baseline.ext3\n')
            env['UNET_CONFIG_FILE'] = str(config)
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('dedicated overlay', result.stderr)

    def test_submit_dry_run_requests_gpu_and_absolute_logs(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            run = p / 'run'
            run.mkdir()
            (run / 'plan.json').write_text('{}')
            config = p / 'cluster.env'
            config.write_text(f'export UNET_CONTAINER_IMAGE=/fake.sif\nexport UNET_OVERLAY={p}/unet-baseline.ext3\nexport SLURM_ACCOUNT=test-account\nexport UNET_CACHE={p}/cache\n')
            bin_dir = p / 'bin'
            bin_dir.mkdir()
            sbatch = bin_dir / 'sbatch'
            sbatch.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            sbatch.chmod(0o755)
            env = dict(os.environ, UNET_CONFIG_FILE=str(config), PATH=str(bin_dir)+os.pathsep+os.environ['PATH'])
            result = subprocess.run(['bash', str(ROOT / 'nyu' / 'submit.sh'), 'generate', str(run), '--parsable'],
                                    env=env, check=True, capture_output=True, text=True)
            for expected in ['--gres=gpu:1', '--partition=c12m85-a100-1', '--export=ALL',
                             '--account=test-account', f'--output={run}/slurm-%x-%j.out']:
                self.assertIn(expected, result.stdout)

            cpu = subprocess.run(['bash', str(ROOT / 'nyu' / 'submit.sh'), 'metrics-cpu', str(run), '--parsable'],
                                 env=env, check=True, capture_output=True, text=True)
            self.assertIn('--partition=n2c48m24', cpu.stdout)
            self.assertIn('--job-name=unet-metrics-cpu', cpu.stdout)
            self.assertNotIn('--gres=', cpu.stdout)


    def test_cpu_job_skips_gpu_bindings_and_passes_cpu_to_evaluator(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            run, cache, bin_dir = p / 'run', p / 'cache', p / 'bin'
            for folder in (run, cache, bin_dir):
                folder.mkdir()
            tools = {
                'flock': '#!/bin/bash\nexit 0\n',
                'conda': '#!/bin/bash\nexit 0\n',
                'python': '#!/bin/bash\nprintf "PYTHON_ARG=%s\\n" "$@"\n',
                'singularity': '#!/bin/bash\nprintf "RUNTIME_ARG=%s\\n" "$@"\nsed \'/source .*unet-miniforge3.*conda.sh/d\' | /bin/bash\n',
            }
            for name, body in tools.items():
                tool = bin_dir / name
                tool.write_text(body)
                tool.chmod(0o755)
            env = dict(os.environ, PATH=str(bin_dir)+os.pathsep+os.environ['PATH'],
                       UNET_DIR=str(ROOT), UNET_WORKDIR=str(run), UNET_CACHE=str(cache),
                       UNET_OVERLAY=str(p / 'unet-baseline.ext3'), UNET_CONTAINER_IMAGE='/fake.sif',
                       UNET_STAGE='metrics-cpu', UNET_CHECKPOINT='', UNET_REAL_DIR='')
            result = subprocess.run(['bash', str(ROOT / 'nyu' / 'job.sh')], env=env,
                                    check=True, capture_output=True, text=True)
            self.assertNotIn('RUNTIME_ARG=--nv', result.stdout)
            self.assertIn('PYTHON_ARG=metrics', result.stdout)
            self.assertIn('PYTHON_ARG=--device', result.stdout)
            self.assertIn('PYTHON_ARG=cpu', result.stdout)
            self.assertIn('Batch started:', result.stdout)


if __name__ == '__main__':
    unittest.main()
