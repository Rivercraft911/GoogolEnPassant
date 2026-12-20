import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.reporting import v64_early as early


class EarlyTest(unittest.TestCase):
    def test_exact_free_floor_across_doublings(self):
        out = early.curves([.6, .35, .225])
        self.assertAlmostEqual(out["free"]["floor"], .1)
        self.assertAlmostEqual(out["free"]["exponent"], 1.)
        self.assertAlmostEqual(out["free"]["forecast"]["20"], .15)
        self.assertAlmostEqual(out["free"]["forecast"]["180"], .1+1/180)
        self.assertEqual(out["zero"]["floor"], 0.)

    def test_zero_and_inadmissible_curves(self):
        exact = early.curves([.5, .25, .125])
        self.assertAlmostEqual(exact["zero"]["forecast"]["10"], .1)
        self.assertAlmostEqual(exact["free"]["floor"], 0)
        self.assertIsNone(early.curves([.5, .375, .265])["free"])
        self.assertIsNone(early.curves([.5, .4, .2])["free"])
        self.assertIsNone(early.curves([.5, .25, .26])["zero"])
        for wrong in ([.5, .2], [np.nan, .3, .2], [.4, .3, 0]):
            with self.assertRaises(ValueError):
                early.curves(wrong)

    def test_row_pairing_and_invalid_resamples(self):
        with patch.object(early, "BOARDS", 4):
            rows = np.array([.1, .5, .2, .3])
            good = early.bootstrap({m: 1.5*rows/m+.05 for m in early.EARLY}, draws=160)
            self.assertEqual(good["free"]["valid"], 160)
            np.testing.assert_allclose(good["free"]["conditional_interval"]["floor"], [.05, .05])
            bad = early.bootstrap({2: rows, 4: rows, 8: rows*2}, draws=20)
            self.assertEqual(bad["zero"]["invalid"], 20)
            self.assertEqual(bad["free"]["invalid"], 20)
            self.assertNotIn("conditional_interval", bad["free"])
            with self.assertRaises(ValueError):
                early.bootstrap({2: rows, 4: rows, 8: rows[:-1]})

    def test_prior_forecasts_are_unchanged(self):
        prior = early.baseline()
        result = early.frozen(prior)
        self.assertAlmostEqual(result["v63_0.5"]["30"], .14179222418135407)
        prior["scenarios"]["book"][0]["alpha"] += .01
        with self.assertRaises(ValueError):
            early.frozen(prior)
