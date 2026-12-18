import unittest

import numpy as np

from benchmarks.reporting.rev2_teacher_support import support


class SupportTests(unittest.TestCase):
    def setUp(self):
        self.x = np.asarray([[.6, .4], [.5, .5], [.8, .2]], dtype=np.float32)
        self.y = np.asarray([[.1, .9], [.1, .9], [.3, .7]], dtype=np.float32)
        self.s = np.asarray([[0., 1.], [1., -1.], [.5, .2]], dtype=np.float32)
        self.p = np.ones((3, 64))
        self.p[-1, 8:] = 0
        self.legal = np.ones_like(self.s, dtype=bool)

    def test_missing_evaluation_is_never_a_loss(self):
        stats = support(self.x, self.y, self.s, self.p, self.legal)
        other = stats["other"]
        self.assertEqual(other["rows"], 2)
        self.assertEqual(other["disagreements"], 2)
        self.assertEqual(other["scored_both"], 1)
        self.assertEqual(other["change"], 1)
        self.assertEqual(other["bt4_unscored_top"], 1)
        self.assertEqual(other["bt4_known_gap_over_10pp"], 0)
        self.assertEqual(stats["late"]["bt4_worse"], 1)
        self.assertAlmostEqual(stats["late"]["change"], -.3)

    def test_reject_empty_scores_or_illegal_probabilities(self):
        for s, legal in ((self.s, ~self.legal), (np.full_like(self.s, -1), self.legal)):
            with self.assertRaises(ValueError):
                support(self.x, self.y, s, self.p, legal)
