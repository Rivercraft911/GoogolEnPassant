from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import chess
import chess.pgn
import mlx.core as mx

from gep.board import uci_to_idx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import half_arena as arena
    import verify_half_arena as verifier
finally:
    sys.path.pop(0)


def fixed(uci):
    """Give a single move top priority in the mover's frame, otherwise tie."""
    index = uci_to_idx(uci, False)

    def model(pieces, aux, moves, legal):
        ids = moves[:, :, 0] * 64 + moves[:, :, 1]
        return mx.where(legal, ids == index, -1e9), None, None
    return model


class ArenaTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_pair_from_black_turn_and_pgn(self):
        book = self.folder / "book.json"
        line = ["f2f3", "e7e5", "g2g4"]
        book.write_text(json.dumps([{"uci": line}]))
        pgn = self.folder / "games.pgn"
        out = self.folder / "report.json"
        with patch.object(arena, "load_player", side_effect=[fixed("d1h5"), fixed("g1f3")]), \
             redirect_stdout(StringIO()):
            arena.main(["--candidate", str(book), "--pawn", str(book), "--openings", str(book),
                        "--pairs", "1", "--cap", "1", "--out", str(out), "--pgn", str(pgn)])
        report = json.loads(out.read_text())
        self.assertEqual((report["wins"], report["truncated"], report["draws"]), (1, 1, 0))
        self.assertIsNone(report["score"])
        self.assertEqual(report["observed_score_bounds"], [.5, 1.])
        with pgn.open() as stream:
            games = [chess.pgn.read_game(stream) for _ in range(2)]
        self.assertEqual([g.headers["Result"] for g in games], ["0-1", "*"])
        self.assertEqual([g.headers["Black"] for g in games], ["compact-reply", "pawn"])
        for game in games:
            self.assertFalse(game.errors)
            self.assertEqual([m.uci() for m in game.mainline_moves()][:3], line)
        self.assertTrue(games[0].end().board().is_checkmate())

    def test_direct_match_replay_and_checkpoint_names(self):
        book = self.folder / "book.json"
        book.write_text(json.dumps([{"uci": ["f2f3", "e7e5", "g2g4"]}]))
        other = self.folder / "other"
        other.write_bytes(b"other")
        params = ["--candidate", str(book), "--opponent-weights", str(other),
                  "--openings", str(book), "--pairs", "1", "--cap", "1",
                  "--out", str(self.folder / "summary.json"), "--pgn", str(self.folder / "games.pgn"),
                  "--candidate-arch", "echo", "--opponent"]
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            arena.main(params + ["echo"])
        with patch.object(arena, "load_player", side_effect=[fixed("d1h5"), fixed("g1f3")]), redirect_stdout(StringIO()):
            arena.main(params + ["compact-reply"])
        verified = verifier.verify(self.folder, book, book, other)
        self.assertEqual(verified["hashes_checked"], ["pgn", "openings", "echo", "compact-reply"])
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            verifier.verify(self.folder, book, other, book)

    def test_threefold_claim_keeps_opening_history(self):
        start = chess.Board()
        for uci in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6".split():
            start.push_uci(uci)
        self.assertIsNone(start.outcome(claim_draw=True))
        records = arena.play([fixed("f3g1")] * 2, [start], 1)
        report = arena.summarize(records)
        self.assertEqual(report["reasons"], {"THREEFOLD_REPETITION": 2})
        self.assertEqual(report["score"], .5)
        self.assertEqual(len(start.move_stack), 6)

    def test_legal_tie_and_promotion(self):
        promotion = chess.Board("6k1/P7/8/8/8/8/8/6K1 w - - 0 1")
        picks = arena.choices(fixed("a7a8"), [chess.Board(), promotion])
        self.assertEqual([move.uci() for move in picks], ["g1h3", "a7a8q"])

    def test_bootstrap_keeps_colors_together(self):
        # Each opening splits 1-1. Resampling individual games would widen the interval.
        games = {(i, white): (None, "1-0", "CHECKMATE")
                 for i in range(64) for white in (True, False)}
        report = arena.summarize(games)
        self.assertEqual(report["paired_bootstrap_95pct"], [.5, .5])
        self.assertEqual((report["wins"], report["losses"], report["pairs_tied"]), (64, 64, 64))

    def test_book_order_and_duplicate_endpoints(self):
        path = self.folder / "book.json"
        path.write_text(json.dumps([dict(uci=["e2e4"])] * 2))
        self.assertEqual(arena.read_openings(path, 1)[0].peek().uci(), "e2e4")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            arena.read_openings(path, 2)
