import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import numpy as np

from gep.data.prepare import build
from gep.evaluation.puzzle_slices import read_reference, summarize
from gep.training.scale_core import ARCH
from gep.evaluation.scale_eval import _measure, _paired, evaluate


class ScaleEvaluationTests(unittest.TestCase):
    def test_ties_and_paired_error(self):
        scores = np.array([[.7, .7], [1., .5], [.8, .2], [0., 1.]])
        legal = np.ones_like(scores, dtype=bool)
        with mx.stream(mx.cpu):
            p = mx.array([[.5, .5], [1., 0.], [1., 0.], [0., 1.]])
            metrics, old = _measure(mx.zeros((4, 2)), p, scores, legal)
            _, new = _measure(mx.array([[0., 1.]] * 4), p, scores, legal)
        self.assertEqual(metrics["hits"], 3)
        self.assertAlmostEqual(metrics["ce"], np.log(2))
        pair = _paired(old, new)
        self.assertEqual((pair["changed"], pair["gained"], pair["lost"]), (4, 1, 2))
        self.assertEqual(pair["delta_pp"], -25.)
        self.assertAlmostEqual(pair["se_pp"], 50 * np.std([0, -1, -1, 1], ddof=1))

    def test_all_players_and_ablations_without_fens(self):
        board = chess.Board()
        board.push_uci("e2e4")
        data, _ = build([chess.STARTING_FEN, board.fen()], supervised=False)
        data.pop("fen")
        data["score"] = np.full((2, 80), -1., dtype=np.float32)
        data["score"][:, :2] = [.7, .6]
        puzzle = dict(PuzzleId="toy", Rating="1300", FEN=chess.STARTING_FEN, Moves="e2e4 e7e5")
        with tempfile.TemporaryDirectory() as directory, mx.stream(mx.cpu):
            folder = Path(directory)
            boards = folder / "sample.npz"
            np.savez(boards, **data)
            weights = {}
            for name in ("workspace", "compact", "reply", "pawn", "echo-workspace", "echo-recall"):
                weights[name] = folder / f"{name}.safetensors"
                ARCH[name]().save_weights(str(weights[name]))
            weights["pawn-full"] = weights["pawn"]
            with patch("gep.evaluation.scale_eval.read_puzzles", return_value=[puzzle]), patch(
                "gep.evaluation.scale_eval.read_reference", return_value=np.array([False])
            ):
                report = evaluate(weights, boards, puzzles=boards, ablate=True, reference=boards)
            json.dumps(report, allow_nan=False)
            variants = {"workspace-0", "workspace-1", "compact-0", "compact-1",
                        "echo-workspace-0", "echo-workspace-1", "echo-recall-0", "echo-recall-1"}
            self.assertEqual(set(report["arms"]), set(weights) | variants)
            self.assertEqual(set(report["vs_pawn"]), set(report["arms"]) - {"pawn"})
            self.assertEqual(report["vs_pawn"]["pawn-full"]["changed"], 0)
            for arm in report["arms"].values():
                self.assertEqual(arm["n"], 2)
                self.assertEqual(arm["puzzles"]["total"], 1)
                self.assertEqual(arm["puzzles"]["below_70"]["total"], 1)
                self.assertNotIn("solved_flags", arm["puzzles"])

    def test_paired_reference_and_95_percent_goal(self):
        puzzles = [dict(PuzzleId=str(i), Rating=1200) for i in range(10_000)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            rows = [f"{i},{int(i < 7464)}\n" for i in reversed(range(10_000))]
            path.write_text("PuzzleId,solved\n" + "".join(rows))
            released = read_reference(path, puzzles)
            self.assertTrue(released[0])
            self.assertFalse(released[-1])
            solved = released.copy()
            solved[0] = False
            solved[-2:] = True
            result = summarize(puzzles, solved, released)
            self.assertEqual((result["target"], result["needed"]), (9500, 2035))
            self.assertEqual((result["retained"], result["lost"], result["gained"]), (7463, 1, 2))
            self.assertEqual(result["released_missed"], 2536)
            puzzles[0]["PuzzleId"] = "other"
            with self.assertRaisesRegex(ValueError, "Puzzle IDs"):
                read_reference(path, puzzles)

    def test_rating_edges_and_exactly_seventy_percent(self):
        ratings = [1199] * 10 + [1200, 1600, 2000, 2400, 2800, 3456]
        puzzles = [dict(Rating=x) for x in ratings]
        released = [True] * 7 + [False] * 9
        report = summarize(puzzles, [True] * 16, released)
        self.assertEqual([b["total"] for b in report["bands"].values()], [10, 1, 1, 1, 1, 2])
        self.assertEqual(report["below_70"]["total"], 6)
        self.assertEqual(report["below_70"]["gained"], 6)
