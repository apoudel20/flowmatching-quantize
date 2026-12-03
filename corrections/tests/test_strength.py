"""Closed-loop strength of a state-aware band table (CPU, seconds)."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from corrections import sampling, state, strength

STEPS, SIZE, SHAPE = 8, 16, (3, 16, 16)
GRID = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]


def reference(x, t):
    return (0.3 * torch.tanh(x.flip(1)) - x) / (1.0 - 0.9 * t)


def weak(x, t):
    return 0.8 * reference(x, t)


def rows(leftover, gain):
    return [{'strength': s, 'finite': True, 'leftover_noise': [a] * 5, 'signal_gain': [g] * 5} for s, a, g in zip(GRID, leftover, gain)]


class Crossing(unittest.TestCase):
    def test_interpolates_between_grid_points(self):
        self.assertAlmostEqual(strength.crossing([0, 1, 2], [0.3, 0.1, -0.1]), 1.5)
        self.assertAlmostEqual(strength.crossing([0, 1, 2], [0.4, 0.8, 1.2], target=1.0, falling=False), 1.5)
        self.assertIsNone(strength.crossing([0, 1, 2], [0.3, 0.2, 0.1]))
        self.assertEqual(strength.crossing([0, 1, 2], [-0.1, -0.2, -0.3]), 0.0)
        self.assertAlmostEqual(strength.crossing([2, 0, 1], [-0.1, 0.3, 0.1]), 1.5)        # order of the grid is free
        self.assertAlmostEqual(strength.crossing([0, 1, 2], [1.2, 1.1, 0.9], target=1.0, falling=None), 1.5)
        self.assertAlmostEqual(strength.crossing([0, 1, 2], [0.4, 0.8, 1.2], target=1.0, falling=None), 1.5)

    def test_slow_crossings_with_the_gain_below_one(self):
        """Band-mean leftover noise that falls slowly and crosses zero just before or just after strength 3 while
        the signal gain stays below 1: both rules take the crossing, and nothing is an edge choice."""
        late = [0.1428, 0.1165, 0.0912, 0.0669, 0.0445, 0.0217, 0.0009, -0.0176, -0.0348]
        early = [0.2220, 0.1807, 0.1405, 0.1031, 0.0672, 0.0315, -0.0010, -0.0319, -0.0597]
        gain = [0.84, 0.86, 0.88, 0.89, 0.91, 0.92, 0.93, 0.94, 0.95]
        for curve, expected in ((late, 3.02), (early, 2.98)):
            for two_sided in (False, True):
                choice = strength.choose(rows(curve, gain), two_sided)
                self.assertAlmostEqual(choice['strength'], expected, places=2)
                self.assertFalse(choice['edge'])
                self.assertIsNone(choice['unit_gain'])


class Choice(unittest.TestCase):
    def test_two_sided_stops_at_unit_gain_when_it_comes_first(self):
        leftover = [0.18, 0.16, 0.12, 0.09, 0.05, 0.00, -0.05, -0.10, -0.18]
        gain = [0.49, 0.62, 0.76, 0.89, 1.05, 1.24, 1.41, 1.60, 1.79]
        one, two = strength.choose(rows(leftover, gain)), strength.choose(rows(leftover, gain), two_sided=True)
        self.assertAlmostEqual(one['strength'], 2.5)
        self.assertAlmostEqual(two['strength'], 1.84, places=2)
        self.assertEqual(two['zero'], one['zero'])

    def test_edge_choices_are_flagged_and_non_finite_rows_dropped(self):
        never = strength.choose(rows([0.3] * 9, [0.5] * 9))
        self.assertTrue(never['edge'])
        self.assertEqual(never['strength'], 4)
        already = strength.choose(rows([-0.1] * 9, [0.5] * 9))
        self.assertTrue(already['edge'])
        self.assertEqual(already['strength'], 0)
        broken = rows([0.2, 0.1, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7], [0.5] * 9)
        broken[2]['finite'] = False                                      # strength 1 dropped: 0.5 -> 1.5 bracket
        self.assertAlmostEqual(strength.choose(broken)['strength'], 0.5 + 0.1 / 0.3, places=2)


class Sweep(unittest.TestCase):
    def test_an_exact_table_is_left_at_strength_one(self):
        """A pure velocity scaling is inverted exactly by the least-squares table in the band rows, so the corrected
        sampler follows the reference at strength 1 (up to the DC bin, which fit_state leaves alone without a band
        table): leftover noise and signal gain reach their targets there, the gain from above in this field."""
        fit_noise = sampling.noise_bank(64, SHAPE, 0)
        table, _ = state.fit_state(state.collect_state(reference, weak, fit_noise, STEPS, 32, 'cpu', SIZE))
        noise = sampling.noise_bank(16, SHAPE, 1)
        found = strength.sweep(reference, weak, table, noise, STEPS, 16, 'cpu', [0, 0.5, 1, 1.5, 2])
        self.assertEqual([row['strength'] for row in found], [0, 0.5, 1, 1.5, 2])
        errors = [row['relative_squared_error'] for row in found]
        self.assertEqual(min(range(5), key=errors.__getitem__), 2)
        self.assertLess(errors[2], 1e-2)
        self.assertGreater(sum(found[0]['signal_gain']) / 5, 1.0)
        for two_sided in (False, True):
            choice = strength.choose(found, two_sided)
            self.assertFalse(choice['edge'])
            self.assertLess(abs(choice['strength'] - 1.0), 0.05)


if __name__ == '__main__':
    unittest.main()
