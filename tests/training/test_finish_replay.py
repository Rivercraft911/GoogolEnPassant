import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import numpy as np

from benchmarks.data.finish_positions import finish_labels, key
from benchmarks.evaluation.finish_conversion import audit
from benchmarks.training import finish_replay as fit


class QueenTable:
    """Minimal WDL fixture for the attacking queen's moves in the two test positions."""
    def probe_wdl(self, board):
        if not board.queens or any(board.is_capture(m) for m in board.legal_moves):
            return 0
        return 2 if board.queens & board.occupied_co[board.turn] else -2


class FinishTests(unittest.TestCase):
    def test_stalemate_by_king_is_excluded(self):
        board = chess.Board("8/8/8/8/5K2/4Q3/8/5k2 w - - 7 7")
        result = finish_labels(board, QueenTable())
        self.assertEqual(result["kind"], "trap")
        self.assertIn("f4f3", result["stale"])
        self.assertTrue(set(result["target"]).isdisjoint(result["stale"]))
        self.assertEqual(key(board), key(board.mirror()))
        result = dict(result, fen=board.mirror().fen())
        result["target"] = ["".join((uci[0], str(9-int(uci[1])), uci[2], str(9-int(uci[3]))))
                            for uci in result["target"]]
        data = fit.endings([result])
        self.assertEqual(int(data["good"].sum()), len(result["target"]))

    def test_immediate_mate_gets_priority(self):
        board = chess.Board("8/5Q2/8/8/8/8/5K1k/8 w - - 0 1")
        info = finish_labels(board, QueenTable())
        self.assertEqual(info["kind"], "mate")
        self.assertTrue(info["target"])
        for m in board.legal_moves:
            b = board.copy()
            b.push(m)
            self.assertEqual(m.uci() in info["target"], b.is_checkmate())

    def test_controls_preserve_masks_and_schedule(self):
        order = fit.order(32, 9)
        np.testing.assert_array_equal(np.sort(order), np.arange(256))
        np.testing.assert_array_equal((order >= 224).reshape(-1, 32).sum(1), np.full(8, 4))
        legal = np.array([[True, True, False], [True, True, True]])
        good = np.array([[True, False, False], [True, False, True]])
        perturbed = fit.shuffle(legal, good, 19)
        np.testing.assert_array_equal(perturbed.sum(1), good.sum(1))
        self.assertFalse(perturbed[~legal].any())

    def test_objective_anchors_both_arms_on_legal_moves(self):
        with mx.stream(mx.cpu):
            logits = mx.log(mx.array([[3., 1., 99.], [1., 2., 1.]]))
            net = lambda *args: (logits, None, None)
            legal = mx.array([[True, True, False], [True, True, True]])
            good = mx.array([[True, True, False], [False, True, True]])
            policy = mx.array([[0., 1., 0.], [0., 0., 0.]])
            total, parts = fit.objective(net, None, None, None, legal, good, policy,
                                         mx.array([False, True]), logits)
            self.assertAlmostEqual(float(total.item()), (-np.log(.25)-np.log(.75))/2, places=6)
            self.assertAlmostEqual(float(parts[1].item()), 0., places=6)

    def test_draw_or_cap_in_a_winning_position_is_not_conversion(self):
        table = type("Table", (), {"probe_wdl": lambda self, board: 2})()
        fen = "7k/8/8/4P3/8/8/8/K7 w - - 0 1"
        record = dict(fen=fen, wdl=2, line=["e5e6"], result="*", reason="PLY_LIMIT")
        _, got = audit([record], [dict(fen=fen, wdl=2)], table, set())
        self.assertEqual(got[2], [False])
        with self.assertRaises(ValueError):
            audit([dict(record, reason="STALEMATE")], [dict(fen=fen, wdl=2)], table, set())

    def test_cli_requires_explicit_execute(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "train.json").write_text(json.dumps([{}]*4))
            with patch("sys.argv", ["fit", "--work", temp, "--data", temp, "--size", "book", "--out", temp]), \
                    patch.object(fit, "fit") as runner:
                fit.main()
                runner.assert_not_called()
