"""Opt-in spectral energy loss for the trajectory fit (CPU, seconds)."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import corrections as C
from corrections import fitting


def v_fp(x, t):
    return (1.0 - t) * torch.tanh(x) + 0.3 * torch.sin(2.0 * x)


def v_q(x, t):
    return 0.8 * v_fp(x, t)


def bank(seed, n=8):
    return torch.randn(n, 3, 8, 8, generator=torch.Generator().manual_seed(seed))


class TrajLossTests(unittest.TestCase):
    def setUp(self):
        self.noise, self.val_z = bank(0), bank(1)
        self.target = C.euler(v_fp, self.noise, 4)
        self.val_t = C.euler(v_fp, self.val_z, 4)

    def test_fit_traj_invalid_loss_raises(self):
        with self.assertRaises(ValueError):
            fitting.fit_traj(v_q, self.noise, self.target, 4, bins=2, updates=1, batch=8, device='cpu',
                             recompute=False, loss='bogus')

    def test_fit_traj_default_mse_unchanged(self):
        kwargs = dict(bins=2, updates=5, batch=8, lr=5e-2, seed=3, device='cpu', recompute=False)
        a, _ = fitting.fit_traj(v_q, self.noise, self.target, 4, **kwargs)
        b, _ = fitting.fit_traj(v_q, self.noise, self.target, 4, loss='mse', **kwargs)
        self.assertTrue(torch.equal(a.a, b.a))
        self.assertTrue(torch.equal(a.beta, b.beta))

    def test_fit_traj_spectral_energy_runs_and_reduces_loss(self):
        correction, log = fitting.fit_traj(v_q, self.noise, self.target, 4, bins=2, updates=15, batch=8, lr=5e-2,
                                           validation=(self.val_z, self.val_t), evaluate_every=5, device='cpu',
                                           recompute=False, loss='spectral_energy', spectral_weight=0.1)
        self.assertTrue(bool(torch.isfinite(correction.a).all()) and bool(torch.isfinite(correction.beta).all()))
        self.assertLess(log['selected_validation'], log['history'][0]['validation'])
        self.assertGreater(float(correction.a.mean()), 1.05)
        self.assertEqual(log['loss'], 'spectral_energy')


if __name__ == '__main__':
    unittest.main()
