"""Band-wise correction and the leftover-noise diagnostic on synthetic fields (CPU, seconds)."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from corrections import fitting, sampling, spectral

SIZE = 16
BAND_GAIN = torch.tensor([0.95, 0.9, 0.8, 0.7, 0.6, 0.5])        # DC, then the five radial bands
OFFSET = torch.tensor([0.05, -0.02, 0.0]).view(1, 3, 1, 1)


def reference(x, t):
    return (0.3 * torch.tanh(x.flip(1)) - x) / (1.0 - 0.9 * t)


def attenuated(x, t):
    """The reference field with a different gain in every frequency band, plus a per-channel offset."""
    scale = torch.einsum('k,khw->hw', BAND_GAIN, spectral.band_masks(SIZE))
    return torch.fft.ifft2(torch.fft.fft2(reference(x, t)) * scale).real + OFFSET


class SpectralTests(unittest.TestCase):
    def test_masks_partition_the_spectrum(self):
        masks = spectral.band_masks(SIZE)
        self.assertEqual(masks.shape, (6, SIZE, SIZE))
        self.assertTrue(torch.equal(masks.sum(0), torch.ones(SIZE, SIZE)))
        self.assertEqual(float(masks[0].sum()), 1.0)

    def test_identity_at_initialization(self):
        v = torch.randn(4, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(0))
        out = spectral.BandTimeAffine(4, 3, SIZE)(v, 0.3)
        self.assertLess(float((out - v).abs().max()), 1e-5)

    def test_single_gain_is_a_special_case(self):
        v = torch.randn(4, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(1))
        a, beta = torch.rand(4, 3) + 0.5, torch.rand(4, 3) - 0.5
        flat = fitting.TimeBinAffine.from_coefficients(a, beta)
        band = spectral.BandTimeAffine.from_coefficients(a.unsqueeze(-1).expand(4, 3, 6), beta, SIZE)
        self.assertLess(float((flat(v, 0.6) - band(v, 0.6)).abs().max()), 1e-5)

    def test_band_debias_restores_a_band_dependent_attenuation(self):
        noise = sampling.noise_bank(64, (3, SIZE, SIZE), 0)
        steps = 8
        step, band = spectral.collect(reference, attenuated, noise, steps, 32, 'cpu', SIZE)
        correction, log = spectral.fit_band(band, 4, 'debias')
        gains = torch.tensor(log['gain'])
        self.assertLess(float((gains - BAND_GAIN.view(1, 1, -1)).abs().max()), 1e-3)
        fresh = sampling.noise_bank(16, (3, SIZE, SIZE), 1)
        target = sampling.euler(reference, fresh, steps)
        raw = sampling.euler(attenuated, fresh, steps)
        fixed = sampling.euler(attenuated, fresh, steps, correction)
        flat = sampling.euler(attenuated, fresh, steps, fitting.fit_step(step, 4, 'debias')[0])
        error = lambda x: float(((x - target) ** 2).mean())
        self.assertLess(error(fixed), 1e-3 * error(raw))
        self.assertLess(error(fixed), 1e-2 * error(flat))          # one gain per channel cannot undo it

    def test_on_policy_collection_pairs_the_uncorrected_velocity(self):
        noise = sampling.noise_bank(16, (3, SIZE, SIZE), 2)
        _, band = spectral.collect(reference, attenuated, noise, 8, 16, 'cpu', SIZE)
        correction, _ = spectral.fit_band(band, 4, 'debias')
        _, again = spectral.collect(reference, attenuated, noise, 8, 16, 'cpu', SIZE, correction=correction)
        gains = torch.tensor(spectral.fit_band(again, 4, 'debias')[1]['gain'])
        self.assertLess(float((gains - BAND_GAIN.view(1, 1, -1)).abs().max()), 1e-3)

    def test_scaled_moves_between_identity_and_the_fit(self):
        correction = fitting.TimeBinAffine.from_coefficients(torch.full((4, 3), 1.2), torch.full((4, 3), 0.1))
        v = torch.ones(1, 3, 2, 2)
        self.assertTrue(torch.allclose(spectral.scaled(correction, 0.0)(v, 0.1), v))
        self.assertTrue(torch.allclose(spectral.scaled(correction, 1.0)(v, 0.1), correction(v, 0.1)))
        self.assertTrue(torch.allclose(spectral.scaled(correction, 2.0)(v, 0.1), 1.4 * v + 0.2))

    def test_leftover_noise_recovers_a_planted_coefficient(self):
        g = torch.Generator().manual_seed(3)
        clean, noise = torch.randn(256, 3, SIZE, SIZE, generator=g), torch.randn(256, 3, SIZE, SIZE, generator=g)
        bands = spectral.leftover_noise(1.1 * clean + 0.05 * noise, clean, noise)
        self.assertEqual(len(bands), 5)
        for band in bands:
            self.assertAlmostEqual(band['signal_gain'], 1.1, places=5)
            self.assertAlmostEqual(band['leftover_noise'], 0.05, places=5)
            self.assertLess(band['residual_over_reference_energy'], 1e-10)


if __name__ == '__main__':
    unittest.main()
