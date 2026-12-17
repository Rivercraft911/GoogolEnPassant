import unittest

import numpy as np

from benchmarks.reporting.echo2 import paired


class PairedTests(unittest.TestCase):
    def test_resample_shared_boards_after_averaging_seeds(self):
        a = {"loss": np.array([1., 2.]), "hit": np.array([True, False])}
        b = {"loss": np.array([2., 1.]), "hit": np.array([False, True])}
        zero = paired([a, b], [b, a], draws=65)
        self.assertEqual(zero["seeds_with_lower_loss"], 0)
        self.assertEqual(zero["loss_ci95"], [0., 0.])
        self.assertEqual(zero["hits_ci95_pp"], [0., 0.])

    def test_units_and_direction(self):
        a = {"loss": np.array([1., 1.]), "hit": np.array([True, True])}
        b = {"loss": np.array([2., 2.]), "hit": np.array([True, False])}
        paired_stats = paired([a], [b], draws=65)
        self.assertEqual(paired_stats["loss"], -1.)
        self.assertEqual(paired_stats["hits_pp"], 50.)
        self.assertEqual(paired_stats["seeds_with_lower_loss"], 1)
        with self.assertRaises(ValueError):
            paired([a], [])
