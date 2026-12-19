from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import numpy as np

from benchmarks.training import rev2_scale_resume as resume
from gep.board import encode_boards


class ResumeTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(resume.schedule, BLOCKS=6, BLOCK=16, BATCH=3))

    def data(self):
        positions = []
        root = chess.Board()
        for move in list(root.legal_moves)[:16]:
            board = root.copy()
            board.push(move)
            positions.append(board)
        x, aux, _ = encode_boards(positions)
        moves = np.zeros((16, 80, 2), np.uint8)
        moves[:, :2] = [[12, 28], [11, 27]]
        score = np.full((16, 80), -1., np.float32)
        score[:, 0] = .5
        teacher = np.zeros_like(score)
        teacher[:, 1] = 1.
        path = self.root / "source.npz"
        np.savez_compressed(path, x=x.astype(np.uint8), aux=aux.astype(np.uint8), m=moves, score=score,
                            count=np.full(16, 2, np.uint8), teacher=teacher)
        return resume.rev2.load_inputs(path, 16, .8)

    def test_reload_at_a_short_batch(self):
        result = resume.probe(self.root, self.data(), "blunder", 7011, lambda: None)
        self.assertEqual(result["distinct_rows"], 14)
        self.assertEqual(result["tail"], 1)
        self.assertEqual(result["before"]["step"], 3)
        self.assertEqual(result["final_step"], 6)
        self.assertEqual(result["live_loss"], result["resumed_loss"])
        self.assertTrue(result["exact_policy_and_value"])

    def test_compare_rejects_a_changed_optimizer(self):
        snapshots = [dict(step=3, optimizer=o, weights="same") for o in ("before", "changed")]
        with patch.object(resume, "state", side_effect=snapshots), self.assertRaisesRegex(ValueError, "Optimizer"):
            resume.compare(None, None, None, None, 3, lambda: None)

    def test_short_or_missing_tail(self):
        with self.assertRaisesRegex(ValueError, "full training block"):
            resume.probe(self.root, [mx.zeros((1,))], "blunder", 7011, lambda: None)
        with patch.object(resume.schedule, "BLOCK", 24), self.assertRaisesRegex(ValueError, "full training block"):
            resume.probe(self.root, [mx.zeros((24,))], "blunder", 7011, lambda: None)
