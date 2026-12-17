"""Check Echo 2's pooled comparison against an explicit contest of legal moves."""

import unittest

import chess
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from benchmarks.models.echo2 import Echo2, centered_features, compare_moves
from gep.board import encode_fen
from gep.models.backbone import count_params
from gep.models.echo import EchoModel


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(5201)
        self.legal = mx.array([[True, False, True, True], [False, True, False, False],
                               [False, False, False, False]])
        self.hidden = mx.random.normal((3, 4, 32))
        self.pair = mx.random.normal((16, 16))
        # An invalid favorite, two tied legal moves, a forced move and an empty row.
        self.logits = mx.array([[2., 100., -1., 2.], [10., 2., 10., 10.], [0.] * 4])

    def test_matches_explicit_pairwise_margins(self):
        valid = np.asarray(self.legal)[0]
        a, b = np.split(np.asarray(self.hidden)[0, valid].astype(float), 2, axis=-1)
        products = a @ np.asarray(self.pair) @ b.T
        margins = (products - products.T) / np.sqrt(32)
        for pool in ("policy", "uniform"):
            with self.subTest(pool=pool):
                weights = np.exp([0., -3., 0.]) if pool == "policy" else np.ones(3)
                weights /= weights.sum()
                expected = np.zeros((3, 4))
                expected[0, valid] = margins @ weights
                actual = compare_moves(self.hidden, self.logits, self.legal, self.pair, pool)
                np.testing.assert_allclose(actual, expected, atol=2e-6)
                np.testing.assert_array_equal(np.asarray(actual)[~np.asarray(self.legal)], 0.)
                np.testing.assert_array_equal(actual[1:], np.zeros((2, 4)))

    def test_policy_weights_are_detached_but_rivals_learn(self):
        def correction(hidden, logits):
            return compare_moves(hidden, logits, self.legal, self.pair, "policy")[0, 0]

        dh, ds = mx.grad(correction, argnums=(0, 1))(self.hidden, self.logits)
        np.testing.assert_array_equal(ds, np.zeros(self.logits.shape))
        np.testing.assert_array_equal(dh[0, 1], np.zeros(32))
        self.assertGreater(mx.abs(dh[0, 3]).max().item(), 0.)

    def test_centering_uses_only_legal_features(self):
        z = centered_features(self.hidden, self.legal)
        valid = np.asarray(self.legal)[0]
        h = np.asarray(self.hidden)[0, valid].astype(float)
        delta = h - h.mean(axis=0)
        expected = delta / np.sqrt(np.square(delta).mean() + 1e-4)
        np.testing.assert_allclose(np.asarray(z)[0, valid], expected, atol=1e-6)
        np.testing.assert_array_equal(z[1:], np.zeros((2, 4, 32)))
        shifted = mx.where(self.legal[..., None], self.hidden + 1., 200.)
        np.testing.assert_allclose(centered_features(shifted, self.legal), z, atol=1e-6)
        gradient = mx.grad(lambda h: mx.square(centered_features(h, self.legal)).sum())
        self.assertTrue(mx.isfinite(gradient(self.hidden)).all().item())


class Echo2Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        pieces, castle, ep, _ = encode_fen(chess.STARTING_FEN)
        self.board = mx.array(pieces[None], mx.int32), mx.array([[castle, ep]])
        self.moves = mx.array([[[12, 28], [6, 21], [11, 27], [1, 18]]])
        self.legal = mx.ones((1, 4), dtype=mx.bool_)
        self.batch = *self.board, self.moves, self.legal
        mx.random.seed(5202)
        self.parent = EchoModel()

    def test_initial_budget_outputs_and_gradients(self):
        def gradients(model):
            def loss(net):
                scores, _, _ = net(*self.batch)
                return mx.logsumexp(scores[0]) - scores[0, 0]

            _, grads = nn.value_and_grad(model, loss)(model)
            return dict(tree_flatten(grads))

        reference = gradients(self.parent)
        for pool in ("policy", "uniform"):
            with self.subTest(pool=pool):
                mx.random.seed(5202)
                player = Echo2(pool=pool)
                self.assertEqual(count_params(player), 469398)
                self.assertLess(2 * count_params(player), 942057)
                np.testing.assert_array_equal(player.pair, np.zeros((16, 16)))
                for got, want in zip(player(*self.batch), self.parent(*self.batch), strict=True):
                    np.testing.assert_array_equal(got, want)
                actual = gradients(player)
                pair = np.asarray(actual.pop("pair"))
                self.assertTrue(np.isfinite(pair).all())
                self.assertGreater(np.linalg.norm(pair), 0.)
                self.assertEqual(actual.keys(), reference.keys())
                for name in reference:
                    np.testing.assert_allclose(actual[name], reference[name], atol=1e-7, err_msg=name)

    def test_nonzero_comparison_respects_order_padding_and_direct_mode(self):
        for pool in ("policy", "uniform"):
            with self.subTest(pool=pool):
                player = Echo2(pool=pool)
                player.update(self.parent.parameters())
                player.pair = mx.random.normal((16, 16))
                logits, value, reply = player(*self.batch)
                base, v, r = self.parent(*self.batch)
                self.assertGreater(mx.abs(logits - base).max().item(), 1e-6)
                np.testing.assert_array_equal(value, v)
                np.testing.assert_array_equal(reply, r)
                np.testing.assert_array_equal(player(*self.batch, refine=False)[0],
                                              self.parent(*self.batch, refine=False)[0])
                order = mx.array([2, 0, 3, 1])
                padded = mx.concatenate([mx.array([[[-1, 999]]]), self.moves[:, order]], axis=1)
                mask = mx.array([[False, True, True, True, True]])
                new = player(*self.board, padded, mask)[0]
                self.assertEqual(new[0, 0].item(), -1e9)
                np.testing.assert_allclose(new[:, 1:], logits[:, order], atol=1e-6)

    def test_unknown_pool(self):
        with self.assertRaises(ValueError):
            Echo2(pool="max")
        with self.assertRaises(ValueError):
            Echo2(pool="uniform", centered=True)
