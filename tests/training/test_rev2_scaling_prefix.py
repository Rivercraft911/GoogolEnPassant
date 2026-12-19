"""Verify how much work finished shorter schedules can share with one 180M run."""

import unittest

import mlx.core as mx
import numpy as np

from gep.training.scale_core import make_optimizer


class ScalingPrefixTest(unittest.TestCase):
    def test_shared_prefix_ends_at_a_complete_training_block(self):
        def rates(n):
            steps = 2 * n * 977
            optimizer = make_optimizer("muon", steps, 256)
            # Evaluate the two schedules without constructing a network or taking an update.
            return [np.asarray(o._schedulers["learning_rate"](mx.arange(steps, dtype=mx.uint64)))
                    for o in optimizer.optimizers]

        with mx.stream(mx.cpu):
            main = rates(180)
            extra_blocks = 0
            for n in (10, 30, 60):
                shared = 3 * n // 2
                start = shared * 977
                for short, long in zip(rates(n), main, strict=True):
                    np.testing.assert_array_equal(short[:start], long[:start])
                    self.assertLess(short[start+1], long[start+1])
                extra_blocks += 2 * n - shared
            self.assertEqual(extra_blocks * 500_000, 25_000_000)
