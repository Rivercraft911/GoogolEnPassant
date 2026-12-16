from pathlib import Path
import sys
import unittest

import chess
import mlx.core as mx
import numpy as np

from gep.board import predict
from gep.compact_reply import CompactReply

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import outcome_pilot as pilot
finally:
    sys.path.pop(0)


class OutcomeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))

    def test_starts_and_reward(self):
        starts = pilot.openings(80, 55091)
        self.assertEqual(len({tuple(b.move_stack[:2]) for b in starts}), 80)
        self.assertEqual(len({tuple(b.fen().split()[:4]) for b in starts}), 80)
        self.assertTrue(all(len(b.move_stack) == 8 and b.outcome(claim_draw=True) is None
                            for b in starts))
        self.assertEqual(starts[0].move_stack, pilot.openings(1, 55091)[0].move_stack)
        black_win = chess.Outcome(chess.Termination.CHECKMATE, chess.BLACK)
        self.assertEqual(pilot.reward(black_win, True), -1)
        self.assertEqual(pilot.reward(black_win, False), 1)
        draw = chess.Outcome(chess.Termination.STALEMATE, None)
        self.assertEqual(pilot.reward(draw, True), 0)
        self.assertIsNone(pilot.reward(None, True))

    def test_readout_matches_player_and_linear_step(self):
        mx.random.seed(57)
        player = CompactReply()
        player.eval()
        probe = pilot.LogReadout(player)
        boards = pilot.openings(3, 5571)
        before, flips = predict(player, boards)
        actual, _ = predict(probe, boards)
        np.testing.assert_allclose(before, actual, atol=1e-6)
        delta = np.random.default_rng(1).normal(size=32).astype(np.float32) * .01
        player.delta.weight = player.delta.weight + mx.array(delta[None])
        after, _ = predict(player, boards)
        for i, b in enumerate(boards):
            ids = [k for k, _ in pilot.legal_moves(b, flips[i])]
            np.testing.assert_allclose(after[i, ids] - before[i, ids],
                                       probe.hidden[i, :len(ids)] @ delta, atol=1e-6)

    def test_gradient_and_kl(self):
        p = np.array([.25, .75])
        h = np.zeros((2, 32))
        h[0, 0] = 4.
        turn = (p, h, 0)
        games = {0: (1, [turn, turn]), 1: (-1, [turn]), 2: (0, [turn]), 3: (None, [turn])}
        grad, rows = pilot.gradient(games)
        self.assertEqual(len(rows), 4)
        self.assertEqual(grad[0], 1.)
        step, actual = pilot.bounded_step(grad, rows)
        self.assertTrue(0 < np.linalg.norm(step) <= .1)
        after = pilot.softmax(np.log(p) + h @ step)
        self.assertGreater(after[0], p[0])
        self.assertLessEqual(actual, .001)
        self.assertAlmostEqual(actual, p @ (np.log(p) - np.log(after)))
        with self.assertRaises(ValueError):
            pilot.gradient({0: (None, [turn])})
        with self.assertRaises(ValueError):
            pilot.bounded_step(np.zeros(32), rows)

    def test_uncertainty_uses_whole_openings(self):
        before = {(i, side): (None, "1/2-1/2", "STALEMATE")
                  for i in range(32) for side in (True, False)}
        after = {key: (None, "1-0", "CHECKMATE") for key in before}
        change = pilot.paired_change(before, after, 17)
        self.assertEqual(change["paired_interval_pp"], [0., 0.])
        self.assertEqual(change["unchanged"], 32)
        after[(1, True)] = (None, "*", "PLY_LIMIT")
        self.assertIsNone(pilot.paired_change(before, after, 17))
