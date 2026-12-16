import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import numpy as np

from gep.data import build
from gep.echo_workspace import EchoWorkspace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import workspace_reads as bench
finally:
    sys.path.pop(0)


class WorkspaceReadTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(702)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.weights = self.root / "weights.safetensors"
        EchoWorkspace().save_weights(str(self.weights))
        self.lines = [dict(FEN=chess.STARTING_FEN, Moves="e2e4 e7e5 g1f3 b8c6", Rating=1700)]

    def test_batched_paths_match_independent_players(self):
        predict, count = bench.predictor(self.weights)
        self.assertEqual(count, 470494)
        inputs, _, _ = bench.pack(self.lines)
        scores = predict(inputs)
        for key, (rounds, use, move) in bench.PATHS.items():
            direct = EchoWorkspace(rounds=rounds)
            direct.load_weights(str(self.weights), strict=True)
            expected = direct(*inputs, refine=use, move_read=move)[0]
            np.testing.assert_allclose(scores[key], expected, rtol=1e-5, atol=1e-5)

    def test_summary(self):
        features, _ = build([chess.STARTING_FEN], supervised=False)
        scores = np.full((1, 80), -1., np.float32)
        scores[0, 0] = .5
        dev = self.root / "dev.npz"
        np.savez(dev, **features, score=scores)
        puzzles = self.root / "lines.csv"
        puzzles.write_text("test")
        with patch.object(bench, "read_puzzles", return_value=self.lines):
            result = bench.evaluate(self.weights, dev, puzzles)
        self.assertEqual(result["solver_turns"], 2)
        self.assertEqual(result["hard_total"], 1)
        self.assertEqual(result["heads"]["full"]["all_vs_full"]["net"], 0)
        for row in result["heads"].values():
            self.assertEqual(row["hard"], row["solved"])
            self.assertEqual(row["dev"]["n"], 1)
