"""Exercise the matched Echo 2 training path on a few ordinary opening moves."""

import json
from pathlib import Path
import tempfile
import unittest

import chess
import mlx.core as mx
import numpy as np

from benchmarks.training.echo2 import inputs, main
from benchmarks.reporting.echo2 import report
from gep.board import encode_boards, legal_moves


def sample(boards):
    pieces, aux, flips = encode_boards(boards)
    moves = np.zeros((len(boards), 80, 2), np.uint8)
    scores = np.full(moves.shape[:2], -1, np.float32)
    counts = np.zeros(len(boards), np.uint8)
    for i, (board, flip) in enumerate(zip(boards, flips, strict=True)):
        legal = legal_moves(board, flip)
        counts[i] = len(legal)
        moves[i, :len(legal)] = [divmod(k, 64) for k, _ in legal]
        scores[i, 0] = .75
    return dict(x=pieces.astype(np.uint8), aux=aux.astype(np.uint8),
                count=counts, m=moves, score=scores)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.train, self.dev, self.out = root / "train.npz", root / "dev.npz", root / "run"
        board = chess.Board()
        boards = [board.copy()]
        for move in "e4 e5 Nf3 Nc6 Bb5".split():
            board.push_san(move)
            boards.append(board.copy())
        self.data = sample(boards[:4])
        self.mixed = np.zeros_like(self.data["score"])
        self.mixed[:, :2] = [.2, .8]
        np.savez(self.train, **self.data, mixed=self.mixed)
        np.savez(self.dev, **sample(boards[4:]))
        self.args = ["--train", str(self.train), "--dev", str(self.dev),
                     "--out", str(self.out), "--seeds", "1", "--batch", "1"]

    def test_training_only_teacher_and_invalid_data(self):
        train, dev, _ = inputs(self.train, self.dev)
        np.testing.assert_array_equal(train[4], self.mixed)
        np.testing.assert_array_equal(train[5], np.full(4, .75))
        np.testing.assert_array_equal(dev[4][:, 0], np.ones(2))
        self.mixed[:, [1, -1]] = self.mixed[:, [-1, 1]]
        np.savez(self.train, **self.data, mixed=self.mixed)
        with self.assertRaisesRegex(ValueError, "probabilities"):
            inputs(self.train, self.dev)
        with self.assertRaisesRegex(ValueError, "position family"):
            inputs(self.train, self.train)

    def test_matched_training_and_overwrite_guard(self):
        main(self.args)
        runs = [json.loads(p.read_text()) for p in self.out.glob("*.json")]
        self.assertEqual(len(runs), 3)
        self.assertEqual({r["model"] for r in runs}, {"echo", "policy", "uniform"})
        self.assertEqual(len({(r["init"], r["order"]) for r in runs}), 1)
        self.assertEqual({r["params"] for r in runs}, {469142, 469398})
        replay = report(self.out, self.dev, [1])
        self.assertIn("comparison_off", replay["runs"]["policy-1"])
        self.assertNotIn("comparison_off", replay["runs"]["echo-1"])
        (self.out / "echo-1.npz").write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "file mismatch"):
            report(self.out, self.dev, [1])
        with self.assertRaises(FileExistsError):
            main(self.args)
        (self.out / "STOP").touch()
        with self.assertRaisesRegex(SystemExit, "Stop requested"):
            main(self.args)

    def test_centered_followup(self):
        main([*self.args, "--centered"])
        replay = report(self.out, self.dev, [1], centered=True)
        self.assertEqual(replay["runs"]["centered-1"]["params"], 469398)
        self.assertIn("centered_minus_centered_off", replay["differences"])
