import unittest

import numpy as np

from benchmarks.reporting.v64_speed import estimate, summary
from benchmarks.training.v64_label_check import compare


class SpeedReportTests(unittest.TestCase):
    def test_compute_seconds_use_work_per_phase(self):
        self.assertEqual(estimate(1000, 100, 2000, 300), 5)
        with self.assertRaises(ValueError):
            estimate(1000, 0, 2000, 300)

    def test_changed_argmax_separate_from_numerical_changes(self):
        ref = np.array([[.5, .5], [.375, .625]], dtype=np.float32)
        alt = np.array([[.625, .375], [.75, .25]], dtype=np.float32)
        result = compare(ref, alt)
        self.assertEqual(result["flips"], 1)
        self.assertEqual(result["changed_rows"], 2)
        self.assertEqual(result["max_lost_probability"], .25)
        self.assertNotEqual(result["ref"], result["alt"])

    def test_wrong_input_block(self):
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            summary(dict(labels={"source": "a"}, updates={"source": "b"}, games={}, block={}))
