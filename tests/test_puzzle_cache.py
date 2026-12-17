from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import numpy as np

from gep.board import uci_to_idx
from gep.puzzles import score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import puzzle_cache as cache
finally:
    sys.path.pop(0)


class Script:
    def __init__(self, picks):
        self.picks = iter(picks)
        self.batches = []

    def __call__(self, pieces, aux, moves, legal):
        self.batches.append([np.asarray(t).copy() for t in (pieces, aux, moves, legal)])
        picks = mx.array([uci_to_idx(next(self.picks), False) for _ in range(len(pieces))])
        ids = moves[..., 0] * 64 + moves[..., 1]
        # Score padding above any legal candidate to verify explicit masking.
        return mx.where(legal, ids == picks[:, None], 100.), None, None


MATE = "6k1/4Q3/6K1/8/8/8/8/8 b - - 0 1"
PROMOTE = "6k1/P7/8/8/8/8/8/6K1 b - - 0 1"
LINES = [
    dict(PuzzleId="two", FEN=chess.STARTING_FEN, Moves="e2e4 e7e5 g1f3 b8c6"),
    dict(PuzzleId="tie", FEN=chess.STARTING_FEN, Moves="e2e4 g8h6"),
    dict(PuzzleId="mate", FEN=MATE, Moves="g8h8 e7f8"),
    dict(PuzzleId="queen", FEN=PROMOTE, Moves="g8h8 a7a8q"),
    dict(PuzzleId="knight", FEN=PROMOTE, Moves="g8h8 a7a8n"),
]
PICKS = ["e2e4", "d2d3", "a1a8", "e7g7", "a7a8", "a7a8"]


class PuzzleCacheTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))

    def test_grader_and_exact_inputs(self):
        panel = cache.prepare(LINES)
        for batch in (1, 3, 5):
            baseline, fast = Script(PICKS), Script(PICKS)
            old = score(baseline, LINES, batch=batch, return_solved=True)
            new = panel.score(fast, batch=batch, return_solved=True)
            self.assertEqual(new, old)
            self.assertEqual(new["solved_flags"], [False, True, True, True, False])
            self.assertEqual(new["first"], 4)
            for a, b in zip(baseline.batches, fast.batches, strict=True):
                for x, y in zip(a, b, strict=True):
                    self.assertEqual(x.dtype, y.dtype)
                    np.testing.assert_array_equal(x, y)

    def test_early_mate_only_raises_if_chosen(self):
        lines = [dict(PuzzleId="early", FEN=MATE, Moves="g8h8 e7d7 h8g8 d7e8")]
        panel = cache.prepare(lines)
        self.assertEqual(panel.score(Script(["e7d7", "d7e8"]))["solved"], 1)
        for run in (lambda p: score(p, lines), panel.score):
            with self.assertRaisesRegex(ValueError, "Unexpected early mate in early"):
                run(Script(["e7g7", "d7e8"]))

    def test_bad_candidates_and_nonfinite_scores(self):
        panel = cache.prepare(LINES)
        for choices in (panel.count, -panel.count, panel.count[:-1], np.zeros(6)):
            with self.assertRaises(ValueError):
                panel.grade(choices)

        def nonfinite(pieces, aux, moves, legal):
            return mx.full(legal.shape, float("nan")), None, None

        with self.assertRaises(ValueError):
            panel.score(nonfinite)
        with self.assertRaises(ValueError):
            panel.score(nonfinite, batch=0)
        with self.assertRaises(ValueError):
            cache.prepare([])

    def test_integrity_and_invalidation(self):
        with TemporaryDirectory() as folder, patch.object(
                cache.puzzles, "read_puzzles", return_value=LINES) as parse:
            root = Path(folder)
            src, payload, pins = root / "file", root / "cache", root / "pins"
            src.write_text("test CSV")
            sha = cache._digest(src)

            def load():
                return cache.load_puzzle_cache(src, payload, pins, expected_sha256=sha)

            cold, hot = load(), load()
            parse.assert_called_once_with(src)
            self.assertEqual(cold.score(Script(PICKS)), hot.score(Script(PICKS)))
            file, = payload.glob("*.npz")
            file.write_bytes(b"invalid")
            file.with_suffix(".sha256").write_text(cache._digest(file))
            with self.assertRaisesRegex(ValueError, "cache digest"):
                load()
            with patch.object(cache, "VERSION", 9):
                load()
            self.assertEqual(parse.call_count, 2)
            src.write_text("changed CSV")
            with self.assertRaisesRegex(ValueError, "CSV digest"):
                load()
            cache.load_puzzle_cache(src, payload, pins)
            self.assertEqual(parse.call_count, 3)
            with self.assertRaisesRegex(ValueError, "outside"):
                cache.load_puzzle_cache(src, payload, payload / "pins")
