from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_bundle import reference
from benchmarks.data.rev2_calibration import round_trip
from benchmarks.data import rev2_labels as labels
from benchmarks.evaluation.rev2_matches import digest, save
from benchmarks.models.rev2 import build
from benchmarks.training.rev2_accel import choose_mode, check_resume, parity
from benchmarks.training.rev2_hybrid import teacher_probe
from gep.board import encode_boards
from gep.training.core import labeled


class AcceleratorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        boards = []
        for move in chess.Board().legal_moves:
            if move.from_square in (chess.D2, chess.E2) or move.to_square in (chess.D3, chess.E3):
                continue
            b = chess.Board()
            b.push(move)
            for reply in b.legal_moves:
                nxt = b.copy()
                nxt.push(reply)
                boards.append(nxt)
        boards = boards[:128]
        x, aux, _ = encode_boards(boards)
        moves = np.zeros((128, 80, 2), dtype=np.uint8)
        moves[:, :2] = [[12, 28], [11, 27]]
        scores = np.full((128, 80), -1., dtype=np.float32)
        scores[:, :2] = [.4, .6]
        self.dev = self.root / "dev.npz"
        np.savez(self.dev, x=x.astype(np.uint8), aux=aux.astype(np.uint8), m=moves,
                 count=np.full(128, 2, dtype=np.uint8), score=scores)

    def test_reload_and_real_update(self):
        self.assertEqual(check_resume(labeled(self.dev), mx.arange(10), self.root, lambda: None,
                                      batch=2, tail=1), 0.)

    def test_reference_guards(self):
        path = self.root / "reference.safetensors"
        build("blunder", "echo").save_weights(str(path))
        outputs = self.root / "reference.npz"
        reference(path, self.dev, outputs)
        self.assertEqual(parity(self.root)["bf16"]["changed"], 0)
        with np.load(outputs) as f:
            ref = dict(f)
        np.savez(outputs, **dict(ref, legal=~ref["legal"]))
        with self.assertRaisesRegex(ValueError, "Legal slots"):
            parity(self.root)
        np.savez(outputs, **dict(ref, bf16_value=ref["bf16_value"] + 1.))
        with self.assertRaisesRegex(ValueError, "bf16"):
            parity(self.root)

    def test_book_reference(self):
        path = self.root / "book-reference.safetensors"
        build("book", "echo").save_weights(str(path))
        reference(path, self.dev, self.root / "book-reference.npz", size="book")
        self.assertEqual(parity(self.root, "book")["fp32"]["changed"], 0)
        with self.assertRaises(ValueError):
            parity(self.root, "unknown")

    def test_teacher_uses_actual_labels_and_source(self):
        class Teacher:
            sha = next(k for k, v in labels.EXPORTS.items() if v == "f16")
            def __call__(self, x, aux, m, legal):
                return legal.astype(np.float32) / legal.sum(1, keepdims=True).astype(np.float32)
        first = dict(file=self.dev.name, rows=128, sha256=digest(self.dev))
        save(self.root / "manifest.json", dict(shards=[first]))
        with np.load(self.dev) as data:
            batch = dict(data)
        half = Teacher()
        probs, legal = labels.generate(half, batch, batch=32, check=lambda: None)
        full = next(k for k, v in labels.EXPORTS.items() if v == "f32")
        np.savez(self.root / "bt4-reference.npz", source=first["sha256"], export=full,
                 probs=probs, legal=legal, ids=np.arange(128))
        folder = self.root / "tmp"
        folder.mkdir()
        self.assertEqual(round_trip(folder, batch, half, probs)["mean_tv"], 0.)
        with patch("benchmarks.training.rev2_hybrid.Teacher", return_value=half):
            report, key = teacher_probe(self.root, self.root, lambda: None)
        self.assertEqual(report["parity"]["changed"], 0)
        self.assertEqual(key[3], half.sha)
        probs[0, :2] = [0., 1.]
        with self.assertRaisesRegex(ValueError, "precision"):
            labels.parity(labels.unpack(key, legal), probs, legal)

    def test_skip_small_or_noisy_speedups(self):
        samples = dict(ordinary=[1., 1., 1.], contiguous=[.96, .96, .96], fewer_waits=[.4, 1.1, 1.])
        self.assertEqual(choose_mode(samples), "ordinary")
        self.assertEqual(choose_mode(dict(samples, contiguous=[.9, .8, 1.1])), "contiguous")
        with self.assertRaises(ValueError):
            choose_mode(dict(samples, contiguous=[0., 0., 0.]))
