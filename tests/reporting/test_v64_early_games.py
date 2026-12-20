from itertools import product
from unittest import TestCase

import numpy as np

from benchmarks.reporting import v64_early_games as g


class EarlyGameForecast(TestCase):
    def test_ols_reproduces_line_and_skips_constant(self):
        x, target = [2, 4, 8], [10, 30, 60]
        w = g.weights(x, target)
        np.testing.assert_allclose(w@np.ones(3), 1)
        np.testing.assert_allclose(w@(np.array(x)*2-3), np.array(target)*2-3)
        self.assertIsNone(g.weights([2]*3, target))
        with self.assertRaises(ValueError):
            g.weights([2, 3, 4], [2, 3, np.inf])

    def test_incomplete_bounds_include_all_completions(self):
        x = np.array([[[.5, 1.5], [1., 2.], [3., 4.]]])
        coeff = g.weights([1, 2, 3], [4, 5, 6])
        n = np.array([5])
        bounds = g.projected(x, n, coeff)
        values = []
        for index in product((0, 1), repeat=3):
            point = x[0, np.arange(3), list(index)]
            logits = np.log((2*point+.5)/(2*n-2*point+.5))
            values.append(1/(1+np.exp(-coeff@logits)))
        np.testing.assert_allclose(bounds[0, :, 0], np.min(values, axis=0))
        np.testing.assert_allclose(bounds[0, :, 1], np.max(values, axis=0))
        with self.assertRaises(ValueError):
            g.projected(x, np.array([3]), coeff)

    def test_opening_family_and_no_trend(self):
        # The 2:1 family split changes the weighted estimate. Keep both colors together.
        rows = np.array([[[1., 1.]]*3, [[.5, .5]]*3, [[0., 0.]]*3])
        errors = [.4, .3, .25]
        fits = g.early.curves(errors)
        out = g.predict(rows, ["a", "a", "b"], errors, fits)
        self.assertEqual(set(out), {"flat", "zero", "free", "log_positions"})
        self.assertEqual(out["flat"]["10"]["family_interval"], [0., .75])
        for method in out.values():
            for point in method.values():
                np.testing.assert_allclose(point["bounds"], [.5, .5])
        self.assertEqual(out, g.predict(rows, ["a", "a", "b"], errors, fits))
        rows[0, 0, 1] = .5
        with self.assertRaises(ValueError):
            g.predict(rows, ["a", "a", "b"], errors, fits)

    def test_extremes_and_declining_scores(self):
        rows = np.broadcast_to(np.array([1, .5, 0.])[None,:,None], (4,3,2))
        out = g.predict(rows, list("abcd"), [.4, .3, .3], dict(zero=None, free=None))
        self.assertEqual(set(out), {"flat", "log_positions"})
        short, long = [out["log_positions"][n]["bounds"][0] for n in ("10", "60")]
        self.assertGreater(long, 0)
        self.assertLess(long, short)
        self.assertEqual(out["flat"]["60"]["bounds"], [0, 0])
