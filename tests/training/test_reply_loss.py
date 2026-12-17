import unittest

import mlx.core as mx
import numpy as np

from gep.training.reply_loss import contrast, expected_swap_loss, objective


class ReplyLossTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))

    def test_swap_and_padding(self):
        target = mx.array([[[1., 0., 0.], [0., 1., 0.]]])
        d = mx.array([[3., 1., 900.]])
        expected = expected_swap_loss(d, target)
        np.testing.assert_allclose(expected, np.logaddexp(0., -2.), rtol=1e-6)
        np.testing.assert_allclose(expected_swap_loss(-d, target[:, ::-1]), expected)
        np.testing.assert_allclose(expected_swap_loss(mx.zeros_like(d), target), np.log(2.), rtol=1e-6)
        self.assertGreater(expected_swap_loss(-d, target).item(), expected.item())
        grad = mx.grad(lambda val: expected_swap_loss(val, target).sum())(d)
        self.assertEqual(grad[0, 2].item(), 0.)
        self.assertLess(grad[0, 0].item(), 0.)
        self.assertGreater(grad[0, 1].item(), 0.)

    def test_batched_source_destination_and_permutation(self):
        axes = mx.zeros((2, 5, 2, 64))
        axes[0, 2, 0, 4] = 1.5
        axes[0, 3, 1, 7] = .75
        axes[1, 1, 0, 3] = 2.
        pair = mx.array([[2, 3], [0, 1]])
        replies = mx.array([[[4, 7], [4, 6]], [[3, 6], [2, 7]]])
        gap = contrast(axes, pair, replies)
        np.testing.assert_array_equal(gap, [[.75, 1.5], [-2., 0.]])
        np.testing.assert_array_equal(contrast(axes, pair[:, ::-1], replies), -gap)

    def test_frozen_targets_and_distinct_root_policy(self):
        logits = mx.array([[2., 0., -1e9]])
        axes = mx.zeros((1, 3, 2, 64))
        pair = mx.array([[0, 1]])
        replies = mx.array([[[4, 7], [4, 6]]])
        target = mx.array([[[.8, .2], [.3, .7]]])

        def loss(z, t, anchor):
            return objective(z, axes, pair, replies, t, anchor, weight=.1)

        self.assertAlmostEqual(loss(logits, target, logits).item(), .1 * np.log(2.), places=6)
        changed = mx.array([[0., 2., -1e9]])
        grad, teacher, base = mx.grad(loss, argnums=(0, 1, 2))(changed, target, logits)
        self.assertGreater(loss(changed, target, logits).item(), .1 * np.log(2.))
        self.assertGreater(mx.abs(grad).max().item(), 0.)
        self.assertEqual(mx.abs(teacher).max().item(), 0.)
        self.assertEqual(mx.abs(base).max().item(), 0.)

    def test_mismatched_input_shapes(self):
        with self.assertRaises(ValueError):
            expected_swap_loss(mx.zeros((4, 5)), mx.zeros((1, 2, 5)))
        with self.assertRaises(ValueError):
            contrast(mx.zeros((2, 16, 2, 64)), mx.zeros((1, 2)), mx.zeros((2, 10, 2)))
