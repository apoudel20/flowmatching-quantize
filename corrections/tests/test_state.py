"""State-aware band corrections on analytic fields (CPU, seconds)."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from corrections import sampling, spectral, state, tables

STEPS, SIZE, SHAPE = 8, 16, (3, 16, 16)


def reference(x, t):
    return (0.3 * torch.tanh(x.flip(1)) - x) / (1.0 - 0.9 * t)


def weak(x, t):
    return 0.8 * reference(x, t)


def weak_noise_prediction(x, t):
    """The noise prediction x - t v scaled by h = 0.85: v_q = h v + (1 - h) x / t (plain velocity at t = 0)."""
    v = reference(x, t)
    return v if t == 0 else 0.85 * v + 0.15 * x / t


def weak_data_prediction(x, t):
    """The data prediction x + (1 - t) v scaled by g = 0.9: v_q = g v - (1 - g) x / (1 - t)."""
    return 0.9 * reference(x, t) - 0.1 * x / (1.0 - t)


def collect(quantized, correction=None, count=64):
    noise = sampling.noise_bank(count, SHAPE, 0)
    return state.collect_state(reference, quantized, noise, STEPS, 32, 'cpu', SIZE, correction=correction)


class StateFit(unittest.TestCase):
    def test_velocity_scaling_is_the_special_case_without_state_term(self):
        correction, log = state.fit_state(collect(weak))
        self.assertTrue(torch.allclose(correction.P[:, :, 1:], torch.full_like(correction.P[:, :, 1:], 1.25), atol=1e-4))
        self.assertLess(float(correction.R.abs().max()), 1e-4)
        self.assertEqual(log['cells_floored'], 0)

    def test_noise_prediction_scaling_is_recovered_and_inverted(self):
        stats = collect(weak_noise_prediction)
        correction, _ = state.fit_state(stats)
        t = torch.arange(1, STEPS).double() / STEPS
        A, B = 1 / correction.P[1:, :, 1:].double(), (correction.R[1:, :, 1:] / correction.P[1:, :, 1:]).double()
        self.assertTrue(torch.allclose(A, torch.full_like(A, 0.85), atol=1e-3))
        self.assertTrue(torch.allclose(B, (0.15 / t).view(-1, 1, 1).expand_as(B), atol=1e-3))
        x = sampling.noise_bank(4, SHAPE, 1)
        for k in (1, 4, 7):
            fixed = correction(weak_noise_prediction(x, k / STEPS), x, k)
            target = reference(x, k / STEPS)
            centred = lambda z: z - z.mean((2, 3), keepdim=True)               # the DC bin is left uncorrected
            self.assertLess(float((centred(fixed) - centred(target)).abs().max()), 2e-3)

    def test_data_prediction_scaling_is_recovered(self):
        correction, _ = state.fit_state(collect(weak_data_prediction))
        t = torch.arange(STEPS).double() / STEPS
        A, B = 1 / correction.P[:, :, 1:].double(), (correction.R[:, :, 1:] / correction.P[:, :, 1:]).double()
        self.assertTrue(torch.allclose(A, torch.full_like(A, 0.9), atol=1e-3))
        self.assertTrue(torch.allclose(B, (-0.1 / (1 - t)).view(-1, 1, 1).expand_as(B), atol=1e-3))

    def test_corrected_sampler_follows_the_reference(self):
        correction, _ = state.fit_state(collect(weak_data_prediction))
        noise = sampling.noise_bank(16, SHAPE, 2)
        target = sampling.sample(reference, noise, STEPS, 16, 'cpu')
        plain = state.sample_state(weak_data_prediction, noise, STEPS, 16, 'cpu')
        fixed = state.sample_state(weak_data_prediction, noise, STEPS, 16, 'cpu', correction)
        centred = lambda z: z - z.mean((2, 3), keepdim=True)
        error = lambda z: float(((centred(z) - centred(target)) ** 2).mean())
        self.assertLess(error(fixed), 0.01 * error(plain))

    def test_statistics_on_corrected_trajectories_pair_the_uncorrected_velocity(self):
        first, _ = state.fit_state(collect(weak_noise_prediction))
        second, _ = state.fit_state(collect(weak_noise_prediction, correction=first))
        self.assertTrue(torch.allclose(first.P[1:], second.P[1:], atol=2e-3))
        self.assertTrue(torch.allclose(first.R[1:], second.R[1:], atol=2e-3))

    def test_gate_and_fallbacks(self):
        stats = collect(weak)
        identity, log = state.fit_state(stats, gate=2.0, fallback='identity')
        self.assertEqual(log['cells_with_state_term'], 0.0)
        self.assertTrue(torch.equal(identity.P, torch.ones_like(identity.P)))
        self.assertEqual(float(identity.R.abs().max()), 0.0)
        velocity, _ = state.fit_state(stats, gate=2.0, fallback='velocity')
        self.assertTrue(torch.allclose(velocity.P[:, :, 1:], torch.full_like(velocity.P[:, :, 1:], 1.25), atol=1e-5))
        everything, log = state.fit_state(stats, gate=0.0)
        self.assertEqual(log['cells_with_state_term'], 1.0)
        with self.assertRaises(ValueError):
            state.fit_state(stats, gate=0.5, fallback='other')

    def test_dc_row_and_offset_come_from_the_band_table(self):
        noise = sampling.noise_bank(64, SHAPE, 0)
        _, band_stats = spectral.collect(reference, weak, noise, STEPS, 32, 'cpu', SIZE)
        table, _ = spectral.fit_band(band_stats, estimator='debias', index=tables.time_index(STEPS, 'step'))
        correction, _ = state.fit_state(collect(weak), dc=table)
        x, v = sampling.noise_bank(4, SHAPE, 3), sampling.noise_bank(4, SHAPE, 4)
        for k in (0, 3, 7):
            self.assertLess(float((correction(v, x, k) - table(v, k / STEPS)).abs().max()), 1e-3)
        binned, _ = spectral.fit_band(band_stats, estimator='debias')
        with self.assertRaises((ValueError, AttributeError)):
            state.fit_state(collect(weak), dc=binned)

    def test_scaled(self):
        correction, _ = state.fit_state(collect(weak_data_prediction))
        x, v = sampling.noise_bank(2, SHAPE, 5), sampling.noise_bank(2, SHAPE, 6)
        self.assertLess(float((correction.scaled(0.0)(v, x, 3) - v).abs().max()), 1e-5)
        self.assertLess(float((correction.scaled(1.0)(v, x, 3) - correction(v, x, 3)).abs().max()), 1e-6)
        halfway = correction.scaled(0.5)(v, x, 3)
        self.assertLess(float((halfway - 0.5 * (v + correction(v, x, 3))).abs().max()), 1e-5)

    def test_scaled_bands_only_keeps_the_dc_row_and_the_offset(self):
        correction, _ = state.fit_state(collect(weak_data_prediction))
        correction.beta += 0.01                                         # a nonzero offset to keep
        for s in (0.0, 1.0, 2.5):
            banded, plain = correction.scaled(s, bands_only=True), correction.scaled(s)
            self.assertTrue(torch.equal(banded.P[..., 0], correction.P[..., 0]))
            self.assertTrue(torch.equal(banded.beta, correction.beta))
            self.assertTrue(torch.equal(banded.P[..., 1:], plain.P[..., 1:]))
            self.assertTrue(torch.equal(banded.R, plain.R))
        self.assertTrue(torch.equal(correction.scaled(1.0, bands_only=True).P, correction.P))


class JointCollection(unittest.TestCase):
    def test_joint_pass_matches_the_separate_collectors(self):
        noise = sampling.noise_bank(32, SHAPE, 3)
        table, _ = spectral.fit_band(spectral.collect(reference, weak, noise, STEPS, 16, 'cpu', SIZE)[1],
                                     index=tables.time_index(STEPS, 'step'))
        for correction in (None, table):
            step, band, pair = state.collect_joint(reference, weak, noise, STEPS, 16, 'cpu', SIZE, correction=correction)
            step0, band0 = spectral.collect(reference, weak, noise, STEPS, 16, 'cpu', SIZE, correction=correction)
            for key in step.sums:
                self.assertTrue(torch.equal(step.sums[key], step0.sums[key]))
            for key in band.power:
                self.assertTrue(torch.equal(band.power[key], band0.power[key]))
            for key in band.mean:
                self.assertTrue(torch.equal(band.mean[key], band0.mean[key]))
        pair0 = state.collect_state(reference, weak, noise, STEPS, 16, 'cpu', SIZE)
        _, _, pair = state.collect_joint(reference, weak, noise, STEPS, 16, 'cpu', SIZE)
        for key in state.KEYS:
            self.assertTrue(torch.equal(pair.sums[key], pair0.sums[key]))

    def test_time_based_correction_in_the_state_sampler(self):
        noise = sampling.noise_bank(8, SHAPE, 4)
        table, _ = spectral.fit_band(spectral.collect(reference, weak, noise, STEPS, 8, 'cpu', SIZE)[1],
                                     index=tables.time_index(STEPS, 'step'))
        a = sampling.sample(weak, noise, STEPS, 8, 'cpu', table)
        b = state.sample_state(weak, noise, STEPS, 8, 'cpu', table)
        self.assertTrue(torch.equal(a, b))


if __name__ == '__main__':
    unittest.main()
