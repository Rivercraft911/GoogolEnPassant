import unittest

import numpy as np

from benchmarks.selfplay.credit import centered_log_probability, corrected_outcome, group_advantages


class CreditTest(unittest.TestCase):
    def test_control_is_centered_under_actual_policy(self):
        p = np.array([0.1, 0.25, 0.65])
        logits = np.log(p) + 1200
        residuals = [centered_log_probability(logits, i) for i in range(3)]
        self.assertAlmostEqual(np.dot(p, residuals), 0)
        np.testing.assert_allclose(residuals, np.log(p) - np.dot(p, np.log(p)))

    def test_perspective_and_no_clipping(self):
        turns = [([2, 0], 1, 1), ([1, 0], 0, -1)]
        white = corrected_outcome(1, turns, 0.02)
        black = corrected_outcome(0, ((x, j, -s) for x, j, s in turns), 0.02)
        self.assertGreater(white, 1)
        self.assertAlmostEqual(white + black, 1)
        self.assertEqual(corrected_outcome(0.5, [], 1), 0.5)

    def test_baseline_excludes_own_result(self):
        for weight in (0, 0.48724, 1):
            scores = np.array([1, 0, 0.5, 1])
            delta = group_advantages(scores, weight)
            expected = [v - 0.5 - weight * (np.delete(scores, i).mean() - 0.5)
                        for i, v in enumerate(scores)]
            np.testing.assert_allclose(delta, expected)
            np.testing.assert_allclose(group_advantages(1 - scores, weight), -delta)
        self.assertEqual(group_advantages([1], 0.8)[0], 0.5)
        self.assertAlmostEqual(group_advantages([1, 0, 0, 0], 0.49)[0], 0.745)

    def test_bad_inputs(self):
        for scores, weight in (([], 1), ([0.1], 0.3), ([1], 1.2)):
            with self.assertRaises(ValueError):
                group_advantages(scores, weight)
        for logits, j in (([1, np.nan], 0), ([0], -1), ([], 0)):
            with self.assertRaises(ValueError):
                centered_log_probability(logits, j)
        with self.assertRaises(ValueError):
            corrected_outcome(0.5, [([1], 0, 0)], 0.1)
