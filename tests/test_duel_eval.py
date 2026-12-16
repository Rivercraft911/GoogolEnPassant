import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import numpy as np

from gep.data import build
from gep.duel import Duel
from gep.echo_workspace import EchoWorkspace
from gep.puzzles import score
from gep.training import digest, save_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import duel_eval as bench
finally:
    sys.path.pop(0)


class DuelEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(701)
        self.lines = [dict(PuzzleId="a", FEN=chess.STARTING_FEN, Moves="e2e4 e7e5 g1f3 b8c6", Rating=1600),
                      dict(PuzzleId="b", FEN="7k/p1Q5/6K1/8/8/8/8/8 b - - 0 1", Moves="a7a6 c7d8", Rating=2000)]

    def test_alternate_mate_and_paired_counts(self):
        _, records, choices = bench.pack(self.lines)
        idx = np.array([moves.index(row[2]) for moves, row in zip(choices, records, strict=True)])
        changed = idx.copy()
        changed[1] = (idx[1] + 1) % len(choices[1])
        changed[2] = choices[2].index(chess.Move.from_uci("c7g7"))
        flags, owners = bench.grade(records, choices, dict(flat=idx, latent=changed), 2)
        for f in flags.values():
            f.update(dev_hit=f["hit"], dev_choice=f["choice"])
        counts, diff = bench.aggregate(flags, owners, np.array([1600, 2000]), np.array([True, False]))
        self.assertEqual(counts["latent"]["hard_missed_by_released"]["solved"], 1)
        self.assertEqual(counts["latent"]["hard"]["first"], 2)
        self.assertEqual(diff["flat"]["latent"]["hard"]["lost"], 1)
        self.assertEqual(diff["flat"]["latent"]["hard_decisions"]["changed"], 2)
        self.assertEqual(diff["latent"]["flat"]["hard_decisions"]["net"], 1)

    def test_shared_encoding_matches_direct_and_detects_wrong_trunk(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            base = out / "base.safetensors"
            student = EchoWorkspace()
            student.save_weights(str(base))
            for name in bench.ARMS[1:]:
                if name in ("flat", "latent"):
                    player = Duel.from_workspace(base)
                    player.duel.score = mx.random.normal((256,)) * .01
                else:
                    player = student
                folder = out / name
                folder.mkdir()
                path = folder / "model.safetensors"
                player.save_weights(str(path))
                save_json(folder / "result.json", dict(checkpoint=digest(path)))
            board = chess.Board()
            board.push_uci("e2e4")
            data, _ = build([chess.STARTING_FEN, board.fen()], supervised=False)
            data["score"] = np.full((2, 80), -1., dtype=np.float32)
            data["score"][:, :2] = [.7, .6]
            archive = out / "dev.npz"
            np.savez(archive, **data)
            with patch.object(bench, "read_puzzles", return_value=self.lines), patch.object(
                bench, "read_reference", return_value=np.array([True, False])
            ), patch.object(bench, "DECISIONS", 3):
                with patch("builtins.print"):
                    report = bench.evaluate(base, out, archive, archive, archive, batch=3)
            self.assertEqual(report, json.loads((out / "evaluation.json").read_text()))
            self.assertEqual(report["sha256"]["flags"], digest(out / "flags.npz"))
            original = score(student, self.lines, return_solved=True)
            updated = score(player, self.lines, return_solved=True)
            with np.load(out / "flags.npz", allow_pickle=False) as flags:
                np.testing.assert_array_equal(flags["baseline_solved"], original["solved_flags"])
                np.testing.assert_array_equal(flags["latent_solved"], updated["solved_flags"])
            student.square = student.square + 1
            student.save_weights(str(base))
            with self.assertRaisesRegex(ValueError, "square"):
                bench.players(base, out)
