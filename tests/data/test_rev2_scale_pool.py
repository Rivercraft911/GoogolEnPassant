from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import numpy as np

from benchmarks.data.rev2_scale_pool import potential_moves, scan, segments
from benchmarks.data.rev2_scale_read import Selection, verify_segments
from benchmarks.evaluation.rev2_matches import digest
from gep.board import encode_fen, legal_moves


class ScalePoolTests(unittest.TestCase):
    def test_special_moves_are_retained_without_rights(self):
        cases = [
            ("4k3/8/8/3pP3/8/8/3N4/4K3 w - d6 0 1", "e5d6"),
            ("4k3/8/8/8/2pP4/8/8/2K5 b - d3 0 1", "c4d3"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),
            ("4k3/P7/8/8/8/8/8/2R1K3 w - - 0 1", "a7a8q"),
        ]
        for fen, special in cases:
            x, _, _, flip = encode_fen(fen)
            expected = {move.uci(): divmod(slot, 64) for slot, move in legal_moves(chess.Board(fen), flip)}
            self.assertIn(special, expected)
            self.assertTrue(set(expected.values()) <= set(potential_moves(x)))

    def test_native_scanner_rejects_out_of_range_indices(self):
        x = np.zeros((1, 64), dtype=np.uint8)
        m = np.zeros((1, 2, 2), dtype=np.uint8)
        with self.assertRaises(ValueError):
            scan(None, x, m, np.array([3], dtype=np.uint8))
        m[0, 1, 1] = 64
        with self.assertRaises(ValueError):
            scan(None, x, m, np.array([2], dtype=np.uint8))

    def test_segments_cover_selected_offsets_and_skip_empty_sources(self):
        counts = [3, 0, 5, 1, 0, 1]
        plan = segments(counts, 5)
        self.assertEqual(plan, [[[0, 0, 3], [2, 0, 2]], [[2, 2, 5], [3, 0, 1], [5, 0, 1]]])
        verify_segments(counts, plan, 5)
        with self.assertRaises(ValueError):
            segments(counts[:-1], 5)
        with self.assertRaises(ValueError):
            verify_segments(counts, [plan[0], plan[0]], 5)
        with self.assertRaises(ValueError):
            verify_segments(counts, [[plan[0][0]], [plan[0][1], *plan[1]]], 5)
        with self.assertRaises(ValueError):
            verify_segments(counts, [plan[0], [[2, 1, 4], [3, 0, 1], [5, 0, 1]]], 5)

    def test_loader_slices_accepted_ordinals_and_checks_sources(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        selected = Selection.__new__(Selection)
        selected.folder = folder
        selected.sources = {}
        selected.mask = np.array([[0b10110000], [0b01100000]], np.uint8)
        selected.plan = dict(batches=[[[0, 1, 3], [1, 0, 2]]])
        for i in range(2):
            p = folder / f"part{i:02d}.npz"
            x = np.zeros((4, 64), np.uint8)
            x[:, [4, 60]] = [6, 12]
            x[np.arange(4), 8 + np.arange(4) + 4 * i] = 1
            moves = np.zeros((4, 80, 2), np.uint8)
            moves[:, :2] = [[4, 3], [4, 5]]
            score = np.full((4, 80), -1, np.float32)
            score[:, 0] = .5
            np.savez(p, x=x, aux=np.zeros((4, 2), np.uint8), m=moves, count=np.full(4, 2, np.uint8), score=score)
            selected.sources[p.stem] = dict(file=p.name, sha256=digest(p), rows=4)
        with patch("benchmarks.data.rev2_scale_read.BLOCK", 4):
            output = selected.load(0)
            np.testing.assert_array_equal(np.where(output["x"] == 1)[1], [10, 11, 13, 14])
            with self.assertRaises(IndexError):
                selected.load(-1)
            p.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "source"):
                selected.load(0)

    def test_randomized_segment_splits(self):
        rng = np.random.default_rng(514)
        for width in range(2, 36):
            counts = rng.integers(width + 1, size=30).tolist()
            counts.append(-sum(counts) % width)
            plan = segments(counts, width)
            verify_segments(counts, plan, width)
            rows = [(part, row) for part, n in enumerate(counts) for row in range(n)]
            actual = [(i, j) for batch in plan for i, lo, hi in batch for j in range(lo, hi)]
            self.assertEqual(rows, actual)
