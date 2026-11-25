"""The --quantizer team hook in corrections/study.py (CPU, random weights, checkpoint loading stubbed)."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from corrections import study
from quantization import QuantConfig
from quantization.tests.test_quantization import READY, unet


def init_args(out, checkpoint, real, quantizer='standin', quant_config=None):
    return argparse.Namespace(out=out, checkpoint=str(checkpoint), real=str(real), steps=2, weight_bits=4, act_bits=8,
                              weight_clip='mse', bins=4, calibration=8, validation=8, evaluation=8, batch=2,
                              fit_batch=2, traj_updates=1, traj_lr=1e-2, quantizer_calibration=2, pilot_steps=[2],
                              pilot_samples=2, bootstrap=2, traj_screen=2, no_traj_warm=True, quantizer=quantizer,
                              quant_config=quant_config)


class InitTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.ckpt = self.dir / 'ckpt.pt'
        self.ckpt.write_bytes(b'not a real checkpoint')
        self.qcfg = self.dir / 'q.json'
        QuantConfig(weight_bits=4, act_bits=8, act_time_bins=4, calib_samples=2).save(self.qcfg)

    def test_standin_config_has_no_new_keys(self):
        study.init(init_args(self.dir / 'a', self.ckpt, self.dir))
        cfg = json.loads((self.dir / 'a' / 'config.json').read_text())
        self.assertNotIn('quantizer', cfg)
        self.assertNotIn('quant_config', cfg)

    def test_team_config_is_frozen_into_the_run(self):
        study.init(init_args(self.dir / 'b', self.ckpt, self.dir, 'team', str(self.qcfg)))
        cfg = json.loads((self.dir / 'b' / 'config.json').read_text())
        self.assertEqual(cfg['quantizer'], 'team')
        self.assertEqual(cfg['quant_config']['act_time_bins'], 4)
        self.assertEqual((cfg['weight_bits'], cfg['act_bits']), (4, 8))

    def test_team_without_config_is_refused(self):
        with self.assertRaises(ValueError):
            study.init(init_args(self.dir / 'c', self.ckpt, self.dir, 'team', None))


@unittest.skipUnless(READY, 'torchcfm is required')
class StudyTests(unittest.TestCase):
    def test_team_model_is_built_saved_and_reloaded(self):
        d = Path(tempfile.mkdtemp())
        ckpt = d / 'ckpt.pt'
        ckpt.write_bytes(b'stub')
        qcfg = d / 'q.json'
        QuantConfig(weight_bits=4, act_bits=8, act_time_bins=2, calib_samples=2, reservoir=256).save(qcfg)
        study.init(init_args(d / 'run', ckpt, d, 'team', str(qcfg)))
        fp = unet()
        with mock.patch.object(study.tc, 'load_unet', lambda path, device: fp):
            first = study.Study(argparse.Namespace(out=d / 'run', device='cpu'))
            first.quantized()
            self.assertTrue((d / 'run' / 'quantized.qfm').exists())
            manifest = json.loads((d / 'run' / 'quantizer_manifest.json').read_text())
            self.assertIn('packed_file_bytes', manifest)
            second = study.Study(argparse.Namespace(out=d / 'run', device='cpu'))
            second.quantized()
        x = torch.randn(2, 3, 32, 32)
        for t in (0.0, 0.75):
            self.assertTrue(torch.equal(first.v_q(x, t), second.v_q(x, t)))
        x.requires_grad_(True)
        second.v_q(x, 0.5).sum().backward()            # Q-traj needs gradients in x
        self.assertGreater(float(x.grad.abs().sum()), 0)


if __name__ == '__main__':
    unittest.main()
