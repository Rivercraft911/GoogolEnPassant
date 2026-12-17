import unittest

import numpy as np

from benchmarks.reporting.rev2_pairs import bootstrap, contrast, repeated_contrast


class PreferenceCheck(unittest.TestCase):
    def test_reverse_rivals_before_scoring(self):
        # Each rival prefers a different move. The preference based on the
        # first reply matches the opposite rival, the terminals disagree.
        scores = np.zeros((2, 2, 2, 3))
        scores[:, 0, 0, 2] = scores[:, 1, 1, 2] = 1.
        scores[:, 0, 1, 0] = scores[:, 1, 0, 0] = 1.
        result = contrast(scores, np.array([0, 1]), np.array([False, True]))
        self.assertEqual(result["reply_vs_coin"]["points"], .5)
        self.assertEqual(result["terminal_vs_coin"]["points"], -.5)
        self.assertEqual(result["eight_vs_blunder"]["points"], 0.)
        self.assertEqual(result["terminal_vs_reply"]["ci95"], [-1., -1.])

    def test_slot_reversal_and_material_strata(self):
        g = np.random.default_rng(2)
        x = g.random((8, 2, 2, 3))
        j = g.integers(2, size=8)
        late = np.arange(8) < 4
        self.assertEqual(contrast(x, j, late), contrast(x[:, ::-1], 1 - j, late))
        np.testing.assert_array_equal(bootstrap(late[:, None], late), [[.5, .5]])
        with self.assertRaises(ValueError):
            bootstrap(x[:, 0, 0], np.zeros(8, bool))

    def test_repeated_labels_average_every_subset_and_preserve_ties(self):
        data = np.zeros((2, 4, 2, 2, 3))
        data[:, :3, 1, :, 2] = 1.
        data[:, 3, 0, :, 2] = 1.
        result = repeated_contrast(data, [0, 0], [False, True])
        self.assertEqual(result["terminal_1_vs_blunder"]["points"], .375)
        self.assertEqual(result["terminal_2_vs_blunder"]["points"], .375)
        self.assertEqual(result["terminal_4_vs_blunder"]["points"], .5)
        self.assertEqual(result["terminal_4_vs_1"]["ci95"], [.125, .125])
        self.assertEqual(result["terminal_4_vs_reply_4"]["points"], .25)
        self.assertEqual(result, repeated_contrast(data[:, ::-1, ::-1], [1, 1], [False, True]))

    def test_repeated_labels_grade_against_other_rival(self):
        data = np.zeros((2, 4, 2, 2, 3))
        data[:, :, 0, 0, 2] = data[:, :, 1, 1, 2] = 1.
        result = repeated_contrast(data, [0, 1], [False, True])
        self.assertEqual(result["terminal_4_vs_blunder"]["points"], -.5)
        with self.assertRaises(ValueError):
            repeated_contrast(data[:, :3], [0, 1], [False, True])
