from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import numpy as np

from benchmarks.evaluation import rev2_strength as run


class StrengthTest(unittest.TestCase):
    def test_fit_rating_is_inverse(self):
        targets = np.array([1350., 1600., 1900., 2000., 2400., 2500.])
        expected = sum(1 / (1 + 10 ** ((e-targets)/400)) for e in run.LEVELS) / 3
        np.testing.assert_allclose(run.rating(expected), targets, atol=1e-5, rtol=0)
        for value in (0, 1., -1, np.nan):
            with self.assertRaises(ValueError):
                run.rating(value)

    def test_paired_bootstrap_and_cap_bounds(self):
        rows = [dict(suite="chaotic" if i < 3 else "balanced") for i in range(6)]
        pairs = np.tile(np.array([.35, .65] * 3)[None, :, None], (3, 1, 2))
        uncertain = pairs.copy()
        uncertain[:, :, 1] += .025
        stats = run.estimates(dict(pawn=pairs, book=pairs, blunder=uncertain), rows)
        np.testing.assert_allclose(stats["pawn"]["bounds"], [1900, 1900], atol=1e-5)
        self.assertEqual(stats["book"]["minus_pawn_ci95"], [0., 0.])
        self.assertLess(stats["book"]["ci95"][0], 1900.)
        self.assertGreater(stats["book"]["ci95"][1], 1900.)
        self.assertGreater(stats["blunder"]["bounds"][1], 1900.)
        self.assertGreater(stats["blunder"]["minus_pawn_ci95"][1], 0.)
        with self.assertRaises(ValueError):
            run.estimates(dict(pawn=uncertain[..., ::-1]), rows)

    def test_shared_families_and_slots(self):
        books = {}
        for k, offset in (("realistic", 16), ("balanced", 0), ("chaotic", 100)):
            families = list(range(offset, offset + 64)) * 2
            books[k] = ("", [[i] for i in families], families)
        rows = run.sample(books)
        self.assertEqual(rows, run.sample(books))
        self.assertEqual(len({x["line"][0] for x in rows}), 96)
        self.assertEqual(Counter(x["suite"] for x in rows), {k: 32 for k in books})
        self.assertEqual(Counter(x["slot"] for x in rows), {0: 32, 1: 32, 2: 32})
        covered = Counter()
        for block, ids, level, player in run.jobs(rows, ["book", "blunder", "pawn"]):
            self.assertEqual(len({rows[i]["slot"] for i in ids}), 1)
            covered.update((level, player, i) for i in ids)
        self.assertEqual(len(covered), 3 * 3 * 96)
        self.assertEqual(set(covered.values()), {1})
        books["realistic"] = books["balanced"] = ("", [[]] * 32, list(range(32)))
        with self.assertRaises(ValueError):
            run.sample(books)

    def test_replay_counts_engine_moves_for_odd_and_even_openings(self):
        class Engine:
            def configure(self, options):
                self.level = options["UCI_Elo"]

            def play(self, board, limit, game, info):
                assert self.level == 1600 and limit.time == .05
                return chess.engine.PlayResult(next(iter(board.legal_moves)), None, {"nodes": 100})

        def greedy(boards):
            return [next(iter(b.legal_moves)) for b in boards]

        with patch.object(run, "CAP", 3):
            lines = [["e2e4"], ["d2d4", "d7d5"]]
            data = run.play_block(Engine(), 1600, greedy, lines, lambda: None)
            data["identity"] = {"player":"test"}
            self.assertEqual((data["moves"], data["nodes"]), (6, 600))
            run.validate(data, data["identity"], lines)
            with self.assertRaises(ValueError):
                run.validate(data, {}, lines)
            data["moves"] -= 1
            with self.assertRaises(ValueError):
                run.validate(data, data["identity"], lines)

    def test_resume_and_replay(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        starts = [dict(suite="realistic", slot=i%3, line=[uci]) for i, uci in enumerate(("e2e4","d2d4","c2c4"))]
        players = {"pawn": [(None, dict(weights_sha256="fixed"))]}

        def results(engine, level, policy, lines, guard):
            # Two draws by repetition after the first pawn push.
            games = [dict(opening=0, candidate_white=seat, opening_plies=1,
                          line=lines[0]+["g8f6","g1f3","f6g8","f3g1","g8f6","g1f3","f6g8"],
                          result="1/2-1/2", reason="THREEFOLD_REPETITION") for seat in (True, False)]
            return dict(games=games, moves=7, nodes=500, elapsed_s=.5)

        def play(engine, stamp="fixed"):
            run.process(folder, stamp, players, starts, engine, lambda: None)

        with patch.object(run, "play_block", side_effect=results) as choose, patch("builtins.print"):
            play(True)
            play(True)
            self.assertEqual(choose.call_count, 9)
            play(None)
            report = run.read(folder/"report.json")
            self.assertEqual(report["games"], 18)
            self.assertEqual(report["levels"]["pawn"]["1600"]["repetitions"], 6)
            with self.assertRaises(ValueError):
                play(None, "changed")
            next(folder.glob("00-*.json")).unlink()
            with self.assertRaises(FileNotFoundError):
                play(None)


if __name__ == "__main__":
    unittest.main()
