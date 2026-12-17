from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import numpy as np

from gep.baseline import PawnBaseline
from gep.data import build
from gep.duel import Duel, FlatDuel
from gep.echo_workspace import EchoWorkspace
from gep.model import count_params

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import pair_sweep as sweep
    import evaluate_sweep
    from duel_trial import train_comparators
finally:
    sys.path.pop(0)


class PairSweepTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(116)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = self.root / "distill/model.safetensors"
        self.base.parent.mkdir()
        EchoWorkspace().save_weights(str(self.base))
        self.net = Duel.from_workspace(self.base)
        self.x = mx.random.randint(0, 13, (12, 64))
        self.a = mx.zeros((12, 2), mx.int32)
        self.m = mx.random.randint(0, 64, (12, 6, 2))
        self.k = mx.ones((12, 6), mx.bool_)
        self.inputs = self.x, self.a, self.m, self.k
        self.encoded = self.net.features(self.x, self.a), self.a, self.m, self.k
        self.t, self.p = (mx.softmax(mx.random.normal((12, 6)), axis=1) for _ in range(2))
        self.grid = ((.75, 0.), (0., .25), (1., 0.))

    def fit(self, grid):
        return sweep.fit(self.net, self.encoded, self.p, self.t, grid, batch=3,
                         compiled=False, encoded=True)

    def test_same_as_training_both_controls_and_independent_clipping(self):
        heads, losses = self.fit(self.grid)
        self.assertEqual(losses.shape, (4, 2, 3))
        train_comparators(self.root, self.encoded, .25 * self.p + .75 * self.t,
                          batch=3, compiled=False, encoded=True)
        for i, name in enumerate(sweep.ROUTES):
            original = mx.load(str(self.root / name / "model.safetensors"))
            for key in ("score", "gate"):
                np.testing.assert_allclose(getattr(heads, key)[i, 0], original["duel." + key], atol=1e-6)
        reduced, trace = self.fit((self.grid[1],))
        np.testing.assert_allclose(losses[:, :, 1], trace[:, :, 0], atol=1e-6)
        np.testing.assert_allclose(heads.score[:, 1], reduced.score[:, 0], atol=1e-6)
        clipped = sweep.clip(dict(a=mx.array([[[.1, .2], [3., 4.]]])))
        np.testing.assert_allclose(clipped["a"], [[[.1, .2], [.6, .8]]], atol=1e-6)

    def test_predict_matches_standalone_and_forced_moves(self):
        heads, _ = self.fit(self.grid)
        legal = mx.arange(6)[None] < mx.array([1, 3, 5, 2] * 3)[:, None]
        data = self.x, self.a, self.m, legal
        plain, choices = sweep.predict_choices(self.net, heads, data, batch=5, compiled=False)
        np.testing.assert_array_equal(plain, self.net(*data, compare=False)[0].argmax(1))
        for arm, name in enumerate(sweep.ROUTES):
            for i in range(3):
                model = heads.export(self.base, name, i)
                self.assertEqual(isinstance(model, FlatDuel), name == "flat")
                self.assertEqual(count_params(model), 471006)
                np.testing.assert_array_equal(choices[arm, i], model(*data)[0].argmax(1))

    def test_reject_unusable_targets_and_bad_grid(self):
        for grid in ((), ((1.1, 0.),), ((.8, -1.),)):
            with self.assertRaises(ValueError):
                self.fit(grid)
        self.p = mx.zeros_like(self.p)
        with self.assertRaisesRegex(ValueError, "Invalid target"):
            self.fit(self.grid)

    def test_smoke_train_save_reload_score(self):
        shard, teacher, out = (self.root / name for name in
                               ("boards.npz", "teacher.safetensors", "trial"))
        positions = []
        for move in list(chess.Board().legal_moves)[:16]:
            board = chess.Board()
            board.push(move)
            positions.append(board.fen())
        data, _ = build(positions, supervised=False)
        scores = np.full((16, 80), -1., np.float32)
        scores[:, 0] = .9
        np.savez(shard, score=scores, **data)
        PawnBaseline().save_weights(str(teacher))
        with patch.object(mx, "set_default_device"):
            sweep.main(["--base", str(self.base), "--out", str(out), "--teacher", str(teacher),
                        "--shard", str(shard), "--smoke"])
        lines = [dict(PuzzleId="x", FEN=chess.STARTING_FEN, Moves="e2e4 e7e5", Rating=1650)]
        puzzles = self.root / "puzzles.csv"
        puzzles.write_text("toy")
        args = self.base, out, shard, puzzles, self.root / "cache", self.root / "pins"
        with patch.object(evaluate_sweep, "read_puzzles", return_value=lines), \
                patch("gep.puzzles.read_puzzles", return_value=lines):
            report, _, (_, picks) = evaluate_sweep.evaluate(*args)
        self.assertEqual(report["n_dev"], 16)
        self.assertEqual(report["n_hard"], 1)
        self.assertEqual(picks.shape, (2, 15, 1))
        (out / "heads.safetensors").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            evaluate_sweep.evaluate(*args)
