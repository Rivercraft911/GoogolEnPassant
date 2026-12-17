import unittest

import numpy as np

from benchmarks.training.echo2_speed import CONFIGS, REPLAY, example_order, quarter_ends


class SpeedTests(unittest.TestCase):
    def test_first_pass_and_replay_order(self):
        n = 65536
        baseline = example_order(n, 5801)
        longer = example_order(n, 5801, replay=True)
        self.assertEqual(longer.dtype, np.int32)
        np.testing.assert_array_equal(np.sort(baseline), np.arange(n))
        np.testing.assert_array_equal(longer[:n], baseline)
        self.assertEqual(len(longer), 77824)
        counts = np.bincount(longer)
        self.assertEqual(int((counts == 2).sum()), 12288)
        self.assertEqual(counts.max(), 2)
        np.testing.assert_array_equal(longer, example_order(n, 5801, replay=True))
        self.assertFalse(np.array_equal(longer, example_order(n, 5802, replay=True)))

    def test_exposure_and_switch_boundaries(self):
        for name, (batch, staged) in (CONFIGS | REPLAY).items():
            size = len(example_order(65536, 5601, name == "replay128"))
            self.assertEqual(4096 % batch, 0)
            self.assertEqual(quarter_ends(size, batch), tuple(size * i // 4 for i in range(1, 5)))
            if staged:
                self.assertLess(4096, size // 2)
                self.assertLess(size // 2, size * 3 // 4)

    def test_million_position_schedule_keeps_each_tail_once(self):
        for size, steps, tail in [(1_000_000, 7813, 64), (1_187_500, 9278, 44)]:
            ends = quarter_ends(size, 128)
            self.assertEqual(ends[1], (steps // 2) * 128)
            self.assertEqual(ends[2], (steps * 3 // 4) * 128)
            widths = np.diff((0, *ends))
            self.assertTrue((widths > 0).all())
            self.assertEqual(widths.sum(), size)
            self.assertEqual((widths % 128).tolist(), [0, 0, 0, tail])
            self.assertEqual(((widths + 127) // 128).sum(), steps)

    def test_too_small_for_warmup(self):
        with self.assertRaises(ValueError):
            quarter_ends(8192, 128)
