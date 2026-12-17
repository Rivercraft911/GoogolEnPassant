import unittest

import chess
import mlx.core as mx
import numpy as np

from benchmarks.models.rev2 import build
from benchmarks.selfplay.rev2_pairs import inputs
from benchmarks.selfplay.rev2_pairs import rng
from benchmarks.training.rev2_returns import advantage, audit_actions, objective, reference, train


class ReturnTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.data = dict(score=np.array([1., 0., 1.]), shuffled=np.array([0., 1., 0.]),
                         branch=np.zeros(3, int), ply=np.arange(1, 4), next=np.array([2, -1, -1]))
        self.values = np.array([.3, .6, .7])

    def test_same_mover_after_reply_and_terminal_boundary(self):
        for arm, expected in (("reply", [.4, -.6, .3]), ("terminal", [.7, -.6, .3]),
                              ("shuffled", [-.3, .4, -.7])):
            np.testing.assert_allclose(advantage(self.data, self.values, arm), expected)
        self.data["branch"][2] = 1
        with self.assertRaisesRegex(ValueError, "same game"):
            advantage(self.data, self.values, "reply")

    def test_advantage_sign_and_illegal_padding(self):
        prior = mx.array([[0., 0., 1000.]])
        legal = mx.array([[True, True, False]])

        def gradient(credit):
            return np.asarray(mx.grad(lambda z: objective(
                z, legal, prior, mx.array([0]), mx.array([credit]))[0])(prior))

        np.testing.assert_allclose(gradient(0.), 0, atol=1e-6)
        np.testing.assert_allclose(gradient(1.), [[-.5 / .65, .5 / .65, 0]], atol=1e-6)
        np.testing.assert_allclose(gradient(-1.), -gradient(1.), atol=1e-6)

    def test_clipping_only_truncates_favorable_changes(self):
        prior = mx.zeros((1, 2))
        z = mx.array([[.65 * np.log(3.), 0.]])
        for action, credit, expected in ((0, 1., -1.2), (0, -1., 1.5), (1, 1., -.5), (1, -1., .8)):
            _, stats = objective(z, prior == 0, prior, mx.array([action]), mx.array([credit]))
            self.assertAlmostEqual(stats[0].item(), expected, places=5)
            self.assertGreater(stats[1].item(), 0.)

    def test_sampling_audit_rejects_reassigned_action_and_wrong_seat(self):
        meta = dict(cap=6, sample_seed=70)
        played = (rng(70, 4, 4).random(5)[:3] >= .5).astype(np.int32)
        data = dict(self.data, branch=np.ones(3, int), game=np.full(3, 4),
                    legal=np.ones((3, 2), bool), played=played)
        prior = np.zeros((3, 2))
        self.assertEqual(audit_actions(data, prior, meta)["mismatches"], 0)
        played[2] = 1 - played[2]
        with self.assertRaisesRegex(ValueError, "sampling stream"):
            audit_actions(data, prior, meta)
        with self.assertRaisesRegex(ValueError, "Book"):
            audit_actions(dict(data, branch=np.zeros(3, int)), prior, meta)

    def test_update_a_logged_game(self):
        board = chess.Board()
        boards = []
        for uci in ("e2e4", "e7e5", "g1f3"):
            boards.append(board.copy())
            board.push_uci(uci)
        data, _ = inputs(boards)
        data.update(**self.data, played=np.zeros(3, np.int32))
        net = build("blunder", "echo")
        prior, values = reference(net, data, lambda: None)
        row = train(net, data, prior, values, np.array([2, 0, 1]), "reply", lambda: None)
        self.assertEqual(row["steps"], 1)
        self.assertAlmostEqual(row["mean_losses"][1], 0., places=5)
