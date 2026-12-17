import unittest

import mlx.core as mx
import numpy as np

from benchmarks.training.reply_pairs import reply_loss, reply_targets


class ReplyPairTests(unittest.TestCase):
    def test_only_clear_switches_get_weight(self):
        points = [
            [[0, 1], [1, 0.5]],
            [[0.8, 0.1], [0.1, 0.35]],
            [[0, 0.025], [0.3, 0]],
            [[0, 0.7], [0, 0.4]],
            [[0, 0.4], [0.07, 0]],
        ]
        sign, weight = reply_targets(points)
        np.testing.assert_array_equal(sign, [1, -1, 1, 1, 1])
        np.testing.assert_allclose(weight, [1, 1, 0, 0, 0.2])
        for bad in [np.zeros((2, 4)), np.full((1, 2, 2), np.nan), [[[0, -1], [0, 1]]]]:
            with self.assertRaises(ValueError):
                reply_targets(bad)

    def test_reordering_and_shared_bias(self):
        points = np.array([[[0, 1], [1, 0.5]]])
        z = np.zeros((1, 3, 2, 64), np.float32)
        z[0, 2, 0, 1] = 2
        z[0, 0, 0, 3] = 2
        for soft in (False, True):
            def loss(boards, slots, replies, logits=z):
                sign, weight = reply_targets(boards)
                return reply_loss(mx.array(logits), mx.array([slots]), mx.array([replies]),
                                  mx.array(sign), mx.array(weight), soft=soft).item()

            xy = [[1, 2], [3, 4]]
            v = loss(points, [2, 0], xy)
            self.assertLess(v, loss(points, [0, 2], xy))
            # Swapping the sign in the soft loss changes the order of FP32 arithmetic.
            tolerance = np.finfo(np.float32).eps
            self.assertAlmostEqual(v, loss(points[:, ::-1], [0, 2], xy), delta=tolerance)
            self.assertAlmostEqual(v, loss(points[:, :, ::-1], [2, 0], xy[::-1]), delta=tolerance)
            self.assertAlmostEqual(v, loss(points, [2, 0], xy, z + np.arange(64, dtype=np.float32)))

    def test_missing_targets_do_not_train(self):
        z = mx.zeros((2, 3, 2, 64))
        for soft in (True, False):
            def loss(scores):
                return reply_loss(scores, mx.full((2, 2), -1), mx.full((2, 2, 2), -1),
                                  mx.zeros(2), mx.zeros(2), soft=soft)
            self.assertEqual(loss(z).item(), 0)
            self.assertEqual(mx.abs(mx.grad(loss)(z)).sum().item(), 0)
