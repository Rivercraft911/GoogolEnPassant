import unittest

import chess
import mlx.core as mx
import numpy as np

from gep.data.prepare import build
from gep.models.backbone import ReplyModel, count_params
from gep.training.peer import PeerHead, PeerPlayer, peer_target


class PeerTests(unittest.TestCase):
    def setUp(self):
        mx.random.seed(401)
        data, _ = build([chess.STARTING_FEN, "7k/8/6K1/8/8/8/P7/8 b - -"], supervised=False)
        self.pieces, self.aux, self.moves = [
            mx.array(data[k], dtype=mx.int32) for k in ("x", "aux", "m")
        ]
        self.legal = mx.arange(80)[None, :] < mx.array(data["count"])[:, None]

    def test_zero_init_and_policy_only(self):
        base, head = ReplyModel(), PeerHead()
        self.assertLessEqual(count_params(head), 93637)
        player = PeerPlayer(base, head)
        args = self.pieces, self.aux, self.moves, self.legal
        expected = base(*args)
        for actual, reference in zip(player(*args), expected):
            np.testing.assert_array_equal(actual, reference)

        head.out.weight = mx.ones_like(head.out.weight)
        policy, value, reply = player(*args)
        self.assertTrue((policy != expected[0]).any().item())
        self.assertTrue(mx.where(self.legal, True, policy == -1e9).all().item())
        np.testing.assert_array_equal(value, expected[1])
        np.testing.assert_array_equal(reply, expected[2])

    def test_tied_rounds_and_detached_features(self):
        head = PeerHead()
        self.assertEqual(count_params(head), count_params(PeerHead(rounds=1)))
        head.out.weight = mx.ones_like(head.out.weight)
        x = mx.random.normal((2, 64, 96))
        residual = head(x, self.moves, self.legal)
        self.assertTrue(mx.where(self.legal, True, residual == 0).all().item())
        grad = mx.grad(lambda z: head(z, self.moves, self.legal).sum())(x)
        self.assertTrue((grad == 0).all().item())
        head.rounds = 1
        self.assertTrue((head(x, self.moves, self.legal) != residual).any().item())

    def test_mean_of_probabilities_including_forced_moves(self):
        a = mx.array([[0.0, 0.0, -1e9], [9.0, -1e9, -1e9]])
        b = mx.array([[0.0, np.log(9.0), -1e9], [-2.0, -1e9, -1e9]])
        np.testing.assert_allclose(peer_target(a, b), [[0.3, 0.7, 0], [1, 0, 0]], atol=1e-6)
