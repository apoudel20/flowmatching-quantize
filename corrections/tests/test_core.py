"""Corrections on analytic velocity fields (CPU, seconds): identity, the three fits, cost logs, serialization."""
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import corrections as C

GAIN = torch.tensor([0.8, 1.1, 0.9]).view(1, 3, 1, 1)
OFFSET = torch.tensor([0.1, -0.05, 0.0]).view(1, 3, 1, 1)
STEPS = 8


def reference(x, t):
    """A smooth nonlinear field that contracts noise toward a channel-dependent pattern."""
    target = torch.tensor([0.5, -0.3, 0.1]).view(1, 3, 1, 1) + 0.3 * torch.tanh(x.flip(1))
    return (target - x) / (1.0 - 0.9 * t)


def quantized(x, t):
    return GAIN * reference(x, t) + OFFSET


def noisy(x, t):
    return quantized(x, t) + 0.5 * torch.sin(37.0 * x)          # deterministic stand-in for quantization noise


def bank(n, seed):
    return C.noise_bank(n, (3, 4, 4), seed)


class CoreTests(unittest.TestCase):
    def test_identity_correction_reproduces_the_quantized_sampler(self):
        x = bank(8, 0)
        plain = C.euler(quantized, x, STEPS)
        same = C.euler(quantized, x, STEPS, C.TimeBinAffine(4, 3), C.FinalAffine(3))
        self.assertTrue(torch.equal(plain, same))

    def test_time_bins_and_byte_count(self):
        c = C.TimeBinAffine(4, 3)
        self.assertEqual([c.bin(k / 8) for k in range(8)], [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(c.bin(1.0), 3)
        self.assertEqual((C.scalars(c), C.tensor_bytes(c)), (24, 96))
        self.assertEqual(C.scalars(C.FinalAffine(3)), 6)

    def test_per_step_fit_restores_an_exact_gain_and_offset(self):
        x, target = bank(64, 1), C.sample(reference, bank(16, 2), STEPS, 16, 'cpu')
        raw = C.endpoint_error(quantized, bank(16, 2), target, STEPS, 16, 'cpu')
        for states in ('quantized', 'reference'):
            stats = C.collect_step_statistics(reference, quantized, x, STEPS, 32, 'cpu', states)
            for estimator in ('least_squares', 'debias'):
                correction, log = C.fit_step(stats, 4, estimator)
                error = C.endpoint_error(quantized, bank(16, 2), target, STEPS, 16, 'cpu', correction)
                self.assertLess(error, 1e-8 * raw + 1e-9, (states, estimator))
                self.assertTrue(torch.allclose(torch.tensor(log['gain']).float(), GAIN.view(1, 3).expand(4, 3), atol=1e-4))

    def test_least_squares_shrinks_under_noise_and_debias_does_not(self):
        stats = C.collect_step_statistics(reference, noisy, bank(64, 1), STEPS, 32, 'cpu', 'reference')
        shrunk, _ = C.fit_step(stats, 4, 'least_squares')
        unbiased, log = C.fit_step(stats, 4, 'debias')
        self.assertTrue(bool((shrunk.a < unbiased.a).all()))
        self.assertTrue(torch.allclose(unbiased.a * torch.tensor(log['gain']).float(), torch.ones(4, 3), atol=1e-5))

    def test_final_fit_reduces_end_point_error_and_moments_match(self):
        noise = bank(64, 3)
        x_ref, x_q = C.sample(reference, noise, STEPS, 32, 'cpu'), C.sample(quantized, noise, STEPS, 32, 'cpu')
        least, log = C.fit_final(x_q, x_ref)
        self.assertLess(float(((least(x_q) - x_ref) ** 2).mean()), 0.5 * float(((x_q - x_ref) ** 2).mean()))
        self.assertEqual(log['updates'], 0)
        moments, _ = C.fit_final(x_q, x_ref, 'moments')
        fixed = moments(x_q)
        self.assertTrue(torch.allclose(fixed.mean((0, 2, 3)), x_ref.mean((0, 2, 3)), atol=1e-5))
        self.assertTrue(torch.allclose(fixed.std((0, 2, 3)), x_ref.std((0, 2, 3)), atol=1e-4))

    def test_trajectory_fit_lowers_validation_error_and_logs_cost(self):
        noise, held = bank(128, 4), bank(64, 5)
        target, held_target = C.sample(reference, noise, STEPS, 64, 'cpu'), C.sample(reference, held, STEPS, 64, 'cpu')
        before = C.endpoint_error(noisy, held, held_target, STEPS, 64, 'cpu')
        correction, log = C.fit_traj(noisy, noise, target, STEPS, bins=4, updates=150, batch=32, lr=2e-2,
                                     validation=(held, held_target), evaluate_every=25, device='cpu')
        after = C.endpoint_error(noisy, held, held_target, STEPS, 64, 'cpu', correction)
        self.assertLess(after, 0.5 * before)
        self.assertEqual(log['history'][0]['update'], 0)
        self.assertAlmostEqual(log['history'][0]['validation'], before, places=6)
        self.assertEqual(log['quantized_backward_calls'], 150 * STEPS * 32)
        self.assertAlmostEqual(after, log['selected_validation'], places=7)

    def test_recomputed_and_stored_gradients_agree(self):
        x, target = bank(8, 6), C.sample(reference, bank(8, 6), STEPS, 8, 'cpu')
        grads = []
        for recompute in (True, False):
            c = C.TimeBinAffine(4, 3)
            ((C.rollout(noisy, x, STEPS, c, recompute) - target) ** 2).mean().backward()
            grads.append((c.a.grad.clone(), c.beta.grad.clone()))
        self.assertTrue(torch.allclose(grads[0][0], grads[1][0], atol=1e-6))
        self.assertTrue(torch.allclose(grads[0][1], grads[1][1], atol=1e-6))
        self.assertGreater(float(grads[0][0].abs().sum()), 0)

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            c = C.TimeBinAffine.from_coefficients(torch.rand(4, 3), torch.rand(4, 3))
            info = C.save(c, Path(temp) / 'q_step.pt', {'fit_seconds': 1.5})
            back = C.load(Path(temp) / 'q_step.pt')
            self.assertTrue(torch.equal(back.a, c.a) and torch.equal(back.beta, c.beta))
            self.assertEqual((info['scalars'], info['tensor_bytes_fp32'], info['meta']['fit_seconds']), (24, 96, 1.5))


if __name__ == '__main__':
    unittest.main()
