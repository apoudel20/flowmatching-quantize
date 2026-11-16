"""Dry-run the OOD launchers without contacting Slurm or running a container."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import plan, write_json


class NYULaunchTests(unittest.TestCase):
    def test_course_account_resources_and_dependency_forwarding(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            fake = path / 'sbatch'
            fake.write_text('#!/usr/bin/env python3\nimport json,os,sys\nprint(json.dumps({"args":sys.argv[1:],"stage":os.environ["BENCH_STAGE"],"run":os.environ["BENCH_WORKDIR"],"caption_gpu":os.environ.get("BENCH_CAPTIONS_GPU")}))\n')
            fake.chmod(0o755)
            cfg = path / 'cluster.env'
            cfg.write_text('export BENCH_CONTAINER_IMAGE=/fake/image.sif\nexport BENCH_OVERLAY=/fake/env.ext3\nexport SLURM_ACCOUNT=csci_ga_3033-2026fa\n')
            env = dict(os.environ, PATH=f'{path}:{os.environ["PATH"]}', BENCH_CONFIG_FILE=str(cfg))
            for model in ('flux3-klein', 'sana'):
                run = path / f'{model} run with spaces'
                write_json(run / 'plan.json', plan(1, model=model))
                for stage in ('setup', 'prepare', 'preflight', 'captions', 'generate', 'metrics', 'quality'):
                    proc = subprocess.run(['bash', str(ROOT / 'nyu/submit.sh'), stage, str(run),
                                           '--dependency=afterok:123', '--time=00:30:00', '--parsable'],
                                          env=env, check=True, capture_output=True, text=True)
                    result = json.loads(proc.stdout)
                    args = result['args']
                    self.assertIn('--account=csci_ga_3033-2026fa', args)
                    self.assertIn('--dependency=afterok:123', args)
                    self.assertIn('--time=00:30:00', args)
                    self.assertIn('--parsable', args)
                    self.assertEqual(result['run'], str(run))
                    cpu = stage in ('setup', 'prepare') or (stage == 'captions' and model == 'sana')
                    self.assertEqual('--gres=gpu:1' not in args, cpu)
                    self.assertEqual(args[-1], str(ROOT / 'nyu/job.sh'))

    def test_batch_job_replaces_missing_ood_tmp_paths_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            image = path / 'image.sif'
            overlay = path / 'overlay.ext3'
            image.touch()
            overlay.touch()
            runtime = path / 'runtime'
            runtime.write_text('#!/usr/bin/env python3\nimport json,os\nkeys=["TMPDIR","SINGULARITY_TMPDIR","APPTAINER_TMPDIR","SINGULARITY_CACHEDIR","APPTAINER_CACHEDIR"]\nprint(json.dumps({k:{"path":os.environ[k],"exists":os.path.isdir(os.environ[k])} for k in keys}))\n')
            runtime.chmod(0o755)
            env = dict(os.environ, BENCH_DIR=str(ROOT), BENCH_WORKDIR=str(path),
                       BENCH_STAGE='prepare', BENCH_CONTAINER_IMAGE=str(image),
                       BENCH_OVERLAY=str(overlay), BENCH_RUNTIME=str(runtime),
                       TMPDIR='/nonexistent/ood-tmp', SINGULARITY_TMPDIR='/nonexistent/ood-tmp',
                       APPTAINER_TMPDIR='/nonexistent/ood-tmp',
                       SINGULARITY_CACHEDIR='/nonexistent/ood-cache',
                       APPTAINER_CACHEDIR='/nonexistent/ood-cache')
            result = subprocess.run(['bash', str(ROOT / 'nyu/job.sh')], env=env,
                                    check=True, capture_output=True, text=True)
            paths = json.loads(result.stdout)
            self.assertTrue(all(item['exists'] for item in paths.values()))
            self.assertEqual(paths['TMPDIR']['path'], paths['SINGULARITY_TMPDIR']['path'])
            self.assertEqual(paths['TMPDIR']['path'], paths['APPTAINER_TMPDIR']['path'])
            self.assertEqual(paths['SINGULARITY_CACHEDIR']['path'], paths['APPTAINER_CACHEDIR']['path'])
            self.assertTrue(all(not Path(item['path']).exists() for item in paths.values()))

    def test_minimal_image_installer_uses_host_cached_miniforge(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            image = path / 'minimal image.sif'
            overlay = path / 'existing overlay.ext3'
            image.touch()
            overlay.touch()
            cache = path / 'installer cache'
            cache.mkdir()
            (cache / 'Miniforge3-Linux-x86_64.sh').write_text('#!/bin/bash\nexit 0\n')
            runtime = path / 'runtime'
            runtime.write_text('#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps({"args":sys.argv[1:],"guest":sys.stdin.read()}))\n')
            runtime.chmod(0o755)
            # Use a temporary benchmark dir for installation records; no changes to the source tree.
            env = dict(os.environ, BENCH_DIR=str(path), BENCH_WORKDIR=str(path),
                       BENCH_CONTAINER_IMAGE=str(image), BENCH_OVERLAY=str(overlay),
                       BENCH_RUNTIME=str(runtime), BENCH_INSTALL_CACHE=str(cache),
                       SINGULARITY_TMPDIR=str(path))
            output = subprocess.run(['bash', str(ROOT / 'nyu/install_overlay.sh')], env=env,
                                    check=True, capture_output=True, text=True)
            payload = json.loads(next(line for line in output.stdout.splitlines() if line.startswith('{')))
            self.assertIn(str(overlay) + ':rw', payload['args'])
            self.assertIn(str(cache), payload['args'])
            self.assertNotIn('curl ', payload['guest'])
            self.assertNotIn('wget ', payload['guest'])
            self.assertIn('bash "$INSTALLER" -b', payload['guest'])
            self.assertIn('Runtime temporary directory:', output.stdout)

    def test_container_flags_quote_paths_and_mount_read_only(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            image = path / 'cuda image.sif'
            overlay = path / 'my env.ext3'
            image.touch()
            overlay.touch()
            runtime = path / 'fake-runtime'
            runtime.write_text('#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
            runtime.chmod(0o755)
            env = dict(os.environ, BENCH_CONTAINER_IMAGE=str(image), BENCH_OVERLAY=str(overlay),
                       BENCH_RUNTIME=str(runtime), BENCH_DIR=str(ROOT), BENCH_WORKDIR=str(path))
            for gpu in ('0', '1'):
                env['BENCH_USE_GPU'] = gpu
                output = subprocess.run(['bash', str(ROOT / 'nyu/container_exec.sh'), 'python',
                                         'benchmark.py', 'generate', '--workdir', str(path / 'space path')],
                                        env=env, check=True, capture_output=True, text=True)
                args = json.loads(output.stdout)
                self.assertIn(str(overlay) + ':ro', args)
                self.assertEqual('--nv' in args, gpu == '1')
                self.assertEqual(args[-1], str(path / 'space path'))


if __name__ == '__main__':
    unittest.main()
