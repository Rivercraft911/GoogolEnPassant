from unittest import TestCase

import numpy as np

from benchmarks.reporting import v64_transfer as study


class TransferTest(TestCase):
    def test_break_even(self):
        self.assertAlmostEqual(study.break_even(5000, 2500), 1/.0003)
        self.assertAlmostEqual(study.break_even(5000, 2500, runs=2), 2000.)
        with self.assertRaises(ValueError):
            study.break_even(5000, 2500, retained=1.)

    def test_no_same_seed_and_all_cross_combinations(self):
        chosen = {i: np.array([float(i == j) for j in range(2)]) for i in range(2)}
        example = np.eye(2)
        same, diff = study.transfer(chosen, [0, 1], example, example)
        self.assertEqual(same["pairs"], [[0, 1], [1, 0]])
        self.assertEqual(same["pooled"]["loss"]["share"], 0.)
        np.testing.assert_allclose(diff[0], [-.5, -.5])
        cross, _ = study.transfer(chosen, [3, 4], example, example)
        self.assertEqual(len(cross["pairs"]), 4)
        self.assertEqual(cross["pooled"]["loss"]["share"], .5)
        with self.assertRaises(ValueError):
            study.transfer(chosen, [1, 1], example, example)
        with self.assertRaises(ValueError):
            study.transfer(chosen, [0, 3], example, example)
