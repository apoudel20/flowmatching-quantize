"""Step tables, table-indexed fits and the two published per-step rules on analytic fields (CPU, seconds)."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from corrections import fitting, sampling, spectral, tables

STEPS, SIZE = 8, 16


def reference(x, t):
    return (0.3 * torch.tanh(x.flip(1)) - x) / (1.0 - 0.9 * t)


def weak(x, t):
    return 0.8 * reference(x, t)


def fading(x, t):
    """A gain that falls at every step, as a quantized model's does late in sampling."""
    return (1.0 - 0.5 * t) * reference(x, t)


def fading_bands(x, t):
    scale = torch.einsum('k,khw->hw', 1.0 - t * torch.linspace(0.0, 0.6, 6), spectral.band_masks(SIZE))
    return torch.fft.ifft2(torch.fft.fft2(reference(x, t)) * scale).real


def noisy(x, t):
    return reference(x, t) + 0.5 * torch.sin(37.0 * x)


def statistics(quantized, states='quantized'):
    noise = sampling.noise_bank(64, (3, SIZE, SIZE), 0)
    return fitting.collect_step_statistics(reference, quantized, noise, STEPS, 32, 'cpu', states=states)


def error(quantized, correction=None):
    fresh = sampling.noise_bank(16, (3, SIZE, SIZE), 1)
    return float(((sampling.euler(quantized, fresh, STEPS, correction) - sampling.euler(reference, fresh, STEPS)) ** 2).mean())


class TableTests(unittest.TestCase):
    def test_time_index(self):
        self.assertEqual(tables.time_index(8, 'uniform').tolist(), [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(tables.time_index(8, 'step').tolist(), list(range(8)))
        self.assertEqual(tables.time_index(8, 'dyadic').tolist(), [0, 1, 1, 1, 1, 2, 2, 3])
        self.assertEqual(tables.time_index(50, 'dyadic').bincount().tolist(), [19, 16, 8, 4, 2, 1])

    def test_rows_follow_the_sampler_steps(self):
        for steps in (8, 16, 50, 100, 137):
            correction = tables.TableAffine(tables.time_index(steps, 'step'))
            self.assertEqual([correction.bin(k * (1.0 / steps)) for k in range(steps)], list(range(steps)))

    def test_uniform_table_equals_the_time_bins(self):
        stats = statistics(fading)
        binned, _ = fitting.fit_step(stats, 4, 'debias')
        table, _ = tables.fit_table(stats, tables.time_index(STEPS, 'uniform'), 'debias')
        self.assertTrue(torch.allclose(binned.a, table.a) and torch.allclose(binned.beta, table.beta))
        v = torch.randn(2, 3, 4, 4, generator=torch.Generator().manual_seed(0))
        for k in range(STEPS):
            self.assertTrue(torch.allclose(binned(v, k / STEPS), table(v, k / STEPS)))

    def test_per_step_rows_undo_a_gain_that_changes_every_step(self):
        stats = statistics(fading)
        coarse, _ = fitting.fit_step(stats, 4, 'debias')
        fine, log = tables.fit_table(stats, tables.time_index(STEPS, 'step'), 'debias')
        self.assertLess(error(fading, fine), 1e-6 * error(fading))
        self.assertLess(error(fading, fine), 1e-3 * error(fading, coarse))

    def test_band_table_undoes_a_band_gain_that_changes_every_step(self):
        noise = sampling.noise_bank(64, (3, SIZE, SIZE), 0)
        _, band = spectral.collect(reference, fading_bands, noise, STEPS, 32, 'cpu', SIZE)
        coarse, _ = spectral.fit_band(band, 4, 'debias')
        fine, log = spectral.fit_band(band, estimator='debias', index=tables.time_index(STEPS, 'step'))
        self.assertIsInstance(fine, spectral.BandTableAffine)
        self.assertEqual(tuple(fine.a.shape), (STEPS, 3, 6))
        self.assertLess(error(fading_bands, fine), 1e-6 * error(fading_bands))
        self.assertLess(error(fading_bands, fine), 1e-2 * error(fading_bands, coarse))
        half = spectral.scaled(fine, 0.5)
        self.assertIsInstance(half, spectral.BandTableAffine)
        self.assertTrue(torch.allclose(half.a, 1 + 0.5 * (fine.a - 1)))
        self.assertTrue(torch.equal(half.index, fine.index))

    def test_qdrift_is_the_identity_without_quantization_error(self):
        correction, _ = tables.fit_qdrift(statistics(reference, 'reference'))
        self.assertLess(float((correction.a - 1).abs().max()), 1e-6)

    def test_qdrift_ignores_a_pure_attenuation(self):
        # v_q = 0.8 v_fp is fully explained by v_q, so the residual variance and the drift factor vanish.
        correction, _ = tables.fit_qdrift(statistics(weak, 'reference'))
        self.assertLess(float((correction.a - 1).abs().max()), 1e-6)

    def test_qdrift_factor_matches_the_formula(self):
        stats = statistics(noisy, 'reference')
        correction, _ = tables.fit_qdrift(stats)
        self.assertTrue(bool((correction.a >= 1).all()))
        self.assertGreater(float(correction.a.max()), 1.0)
        k = STEPS - 1

        def expected(s):
            mf, mq = s['f'] / s['n'], s['q'] / s['n']
            vf, vq, cov = s['ff'] / s['n'] - mf * mf, s['qq'] / s['n'] - mq * mq, s['fq'] / s['n'] - mf * mq
            return float(1 + (1 / STEPS) / (2 * (1 - k / STEPS)) * (vf - cov * cov / vq))

        for channel in range(3):                                      # the published form: one factor per channel
            self.assertAlmostEqual(float(correction.a[k, channel]),
                                   expected({key: value[k, channel] for key, value in stats.sums.items()}), places=5)
        pooled, _ = tables.fit_qdrift(stats, channelwise=False)
        self.assertAlmostEqual(float(pooled.a[k, 0]), expected({key: value[k].sum() for key, value in stats.sums.items()}), places=5)
        self.assertTrue(bool((pooled.a[k] == pooled.a[k, 0]).all()))

    def test_step_scale_inverts_a_pure_attenuation_and_shrinks_toward_one(self):
        stats = statistics(weak)
        correction, _ = tables.fit_step_scale(stats)
        self.assertLess(float((correction.a - 1.25).abs().max()), 1e-5)
        shrunk, _ = tables.fit_step_scale(stats, shrinkage=1e6)
        self.assertLess(float((shrunk.a - 1).abs().max()), 1e-3)
        self.assertLess(error(weak, correction), 1e-6 * error(weak))


if __name__ == '__main__':
    unittest.main()
