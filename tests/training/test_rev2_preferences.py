import unittest

import chess
import mlx.core as mx
import numpy as np

from benchmarks.models.rev2 import build
from benchmarks.selfplay.rev2_pairs import inputs
from benchmarks.training.rev2_preferences import adapt, diagnostic, loss, predict, targets


class PreferenceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.indices = mx.array([[0, 1]])
        self.legal = mx.array([[True, True, True, False]])
        self.prior = mx.array([[-1., 2., 4., 0.]])

    def test_soft_targets_and_sign(self):
        scores = np.array([[[[1, 0, 1], [0, .5, 1]], [[0, 1, 0], [0, 1, 1]]]], np.float32)
        for horizon, expected in zip(("reply", "eight", "terminal"), (.75, .125, .75)):
            y = targets(scores, horizon, False)
            self.assertEqual(y[0], expected)
            self.assertEqual(targets(scores, horizon, True)[0], 1 - expected)
        with self.assertRaises(ValueError):
            targets(scores, "mystery", False)

    def test_neutral_at_parent_and_direction(self):
        def gradient(p):
            return np.asarray(mx.grad(lambda z: loss(
                z, self.legal, self.indices, self.prior, mx.array([p]))[0])(self.prior))

        np.testing.assert_allclose(gradient(.5), 0., atol=2e-6)
        np.testing.assert_allclose(gradient(.75), [[-.25, .25, 0., 0.]], atol=2e-6)
        np.testing.assert_allclose(gradient(.25), -gradient(.75), atol=2e-6)

    def test_kl_catches_third_move_but_ignores_padding(self):
        def values(row):
            return np.asarray(loss(mx.array([row]), self.legal, self.indices,
                                   self.prior, mx.array([.75]))[1])
        a = values([-1., 2., 4., 0.])
        b = values([-1., 2., 6., 0.])
        self.assertGreater(b[1], a[1])
        self.assertEqual(b[0], a[0])
        np.testing.assert_allclose(a, values([-1., 2., 4., 1e9]))

    def test_unobserved_choices_are_separate(self):
        dev = dict(indices=np.array([[1, 0], [0, 1]]), endgame=np.array([False, True]),
                   scores=np.zeros((2, 2, 2, 3)))
        dev["scores"][0, 1, :, -1] = 1.
        dev["scores"][1, 1, :, -1] = .5
        report = diagnostic(np.array([[2, 3, 0], [3, 1, 0]]), np.array([[3, 2, 5], [1, 2, 0]]), dev)
        self.assertEqual(report["other"], 1)
        self.assertEqual(report["restricted_gain"], .75)
        self.assertEqual(report["unrestricted_changes"], 2)

    def test_short_last_batch(self):
        mx.random.seed(4242)
        net = build("blunder", "echo")
        data, _ = inputs([chess.Board()] * 3)
        data["indices"] = np.tile(np.array([[0, 1]], np.int32), (3, 1))
        before = predict(net, data)
        info = adapt(net, data, before, np.ones(3, np.float32), np.arange(3), batch=2, rate=.00003)
        after = predict(net, data)
        self.assertEqual(info["steps"], 2)
        self.assertGreater(after[0, 0] - after[0, 1], before[0, 0] - before[0, 1])
