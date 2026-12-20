from unittest import TestCase

import numpy as np

from benchmarks.reporting import v64_priority as study


class PriorityTest(TestCase):
    def test_tied_scores_preserve_material_groups(self):
        groups = np.repeat([0, 1, 2, 3], [2, 5, 1, 6])
        scores = np.array([1, 2, 1, 1, 2, 2, 2, 4, 1, 1, 1, 1, 2, 2])
        weights = study.half(scores, groups)
        np.testing.assert_allclose(weights, [0, 1, 0, 0, 5/6, 5/6, 5/6, .5, .25, .25, .25, .25, 1, 1])
        for group in np.unique(groups):
            self.assertAlmostEqual(weights[groups == group].mean(), .5)
        with self.assertRaises(ValueError):
            study.half([1, 2, np.nan], [0, 0, 0])

    def test_own_predictions_cannot_change_ranking(self):
        losses = {m: np.random.default_rng(m).random((3, 22)) for m in (1, 5, 10)}
        def run():
            return study.priorities(losses, np.zeros(22), np.zeros(22), {})
        before = run()
        losses[10] += 100
        losses[1][0, 0] += 100
        losses[5][0] *= 4
        after = run()
        for name in before:
            np.testing.assert_array_equal(before[name][0], after[name][0])
        self.assertFalse(np.array_equal(before["progress"][1], after["progress"][1]))

    def test_paired_averages_include_seed_disagreement(self):
        w = np.array([[0., 1.], [1., 0.]])
        gain = np.array([[1., 3.], [4., 2.]])
        rows, diff = study.compare(dict(u=.5*np.ones_like(w), x=w), gain, -gain)
        self.assertEqual(rows["u"]["loss"]["share"], .5)
        self.assertEqual(rows["x"]["loss"]["excess"], 1.)
        self.assertEqual(rows["x"]["loss"]["chosen"], 3.5)
        self.assertEqual(rows["x"]["loss"]["share"], .7)
        self.assertIsNone(rows["x"]["hits"]["share"])
        self.assertEqual(study.intervals(diff, 128), [[0., 0.], [0., 0.], [.5, 1.5], [-1.5, -.5]])
        with self.assertRaises(ValueError):
            study.compare(dict(x=2*w), gain, -gain)
