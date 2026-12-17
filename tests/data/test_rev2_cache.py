from pathlib import Path
import tempfile
import unittest

import chess
import numpy as np

from benchmarks.data.rev2_cache import audit, digest, segment
from gep.board import encode_boards


class Rev2CacheTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        boards = []
        for move in list(chess.Board().legal_moves)[:5]:
            board = chess.Board()
            board.push(move)
            boards.append(board)
        x, aux, _ = encode_boards(boards)
        m = np.zeros((5, 80, 2), np.uint8)
        m[:, :2] = [[12, 28], [11, 27]]
        scores = np.full((5, 80), -1., np.float32)
        scores[:, 0] = np.arange(5) / 5
        self.data = dict(x=x.astype(np.uint8), aux=aux.astype(np.uint8), m=m,
                         count=np.full(5, 2, np.uint8), score=scores)

    def test_mask_before_slice(self):
        mask = self.root / "v27/data/mask.npy"
        path = self.root / "v7/ready/180m/source.npz"
        for p in (mask, path):
            p.parent.mkdir(parents=True)
        np.save(mask, np.packbits([True, False, True, False, True]))
        np.savez(path, **self.data)
        info = dict(file=path.name, sha256=digest(path), mask=mask.name, mask_sha256=digest(mask),
                    rows=5, accepted=3)
        cut = segment(self.root, info, 1, 3)
        np.testing.assert_array_equal(cut["score"], self.data["score"][[2, 4]])
        with self.assertRaises(ValueError):
            segment(self.root, info, 1, 4)
        mask.write_bytes(b"bad mask")
        with self.assertRaisesRegex(ValueError, "digest"):
            segment(self.root, info, 1, 3)

    def test_checks_teacher_and_archive(self):
        path = self.root / "cache.npz"
        soft = np.zeros((5, 80), np.float32)
        soft[:, :2] = [.9, .1]
        np.savez(path, **self.data, teacher=soft)
        stamp = digest(path)
        report = audit(path, self.data, stamp, lambda _: soft[:2], samples=2)
        self.assertEqual(report["checked"], 2)
        with self.assertRaisesRegex(ValueError, "Teacher disagreement"):
            audit(path, self.data, stamp, lambda _: soft[:, ::-1])
        with self.assertRaises(AssertionError):
            audit(path, dict(self.data, score=self.data["score"][::-1]), stamp, lambda _: soft)
        soft[1, 1:3] = [0., .1]
        np.savez(path, **self.data, teacher=soft)
        with self.assertRaisesRegex(ValueError, "Invalid teacher"):
            audit(path, self.data, digest(path), lambda _: soft)
