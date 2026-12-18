import unittest

import numpy as np

from benchmarks.reporting.rev2_depth import paths, variants, coefficients


class DepthTests(unittest.TestCase):
    def test_stored_order(self):
        self.assertEqual(paths(4), [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)])
        pair = np.arange(1, 13).reshape(2, 6).astype(np.float32)
        groups = variants(pair, 4)
        np.testing.assert_array_equal(groups["only_input"][0], [1, 2, 0, 4, 0, 0])
        np.testing.assert_array_equal(groups["only_input"] + groups["remove_input"], pair)
        np.testing.assert_array_equal(groups["exchange"][0], pair[1])
        self.assertEqual(coefficients(pair, 4)["sign_agreements"], 6)

    def test_wrong_size_and_nonfinite(self):
        with self.assertRaises(ValueError):
            variants(np.zeros((2, 6)), 8)
        with self.assertRaises(ValueError):
            coefficients(np.full((2, 6), np.nan), 4)
