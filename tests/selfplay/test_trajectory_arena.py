import json
import unittest

import chess

from benchmarks.selfplay.trajectory_arena import play, summarize


def fixed(uci):
    return lambda boards: [chess.Move.from_uci(uci) for _ in boards]


class TrajectoryArenaTests(unittest.TestCase):
    def test_mixed_turns_batch_and_finished_games_drop_out(self):
        book = [["f2f3", "e7e5", "g2g4"], []]
        batches = [[], []]

        def policy(index):
            def choose(boards):
                batches[index].append([b.ply() for b in boards])
                options = ["e2e4", "e7e5", None, "d8h4" if index == 0 else "b8c6", "b1c3"]
                return [b.push_uci(options[b.ply()]) for b in boards]
            return choose

        games = play((policy(0), policy(1)), book, cap=2)
        self.assertEqual(batches, [[[3, 0], [4, 1]], [[3, 0], [1]]])
        self.assertEqual([g["candidate_white"] for g in games], [True, False] * 2)
        self.assertEqual(games[1], dict(opening=0, candidate_white=False, opening_plies=3,
                                       line=book[0] + ["d8h4"], result="0-1", reason="CHECKMATE"))
        self.assertEqual(games[0]["line"], book[0] + ["b8c6", "b1c3"])
        report = summarize(games)
        self.assertEqual(report["reasons"], {"CHECKMATE": 1, "PLY_LIMIT": 3})
        self.assertEqual((report["wins"], report["draws"], report["incomplete"]), (1, 0, 3))
        self.assertEqual(report["observed_score_bounds"], [.25, 1.])
        self.assertIsNone(report["score"])
        json.dumps([games, report], allow_nan=False)

    def test_threefold_claim_on_last_ply(self):
        line = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6".split()
        games = play((fixed("f3g1"), fixed("f3g1")), [line], cap=1)
        report = summarize(games)
        self.assertEqual(report["draws"], 2)
        self.assertEqual(report["reasons"], {"THREEFOLD_REPETITION": 2})
        self.assertEqual(report["score"], .5)

    def test_all_promotions(self):
        line = "a2a4 h7h5 a4a5 h5h4 a5a6 h4h3 a6b7 h3g2".split()
        for piece in "qrbn":
            uci = "b7a8" + piece
            games = play((fixed(uci), fixed(uci)), [line], cap=1)
            self.assertEqual([g["line"][-1] for g in games], [uci, uci])

    def test_invalid_inputs(self):
        player = fixed("e2e4")
        for book in ([], [[], []], [["0000"]], [["e2e5"]], ["e2e4"],
                     ["f2f3 e7e5 g2g4 d8h4".split()]):
            with self.subTest(book=book), self.assertRaises(ValueError):
                play((player, player), book, cap=1)
        for bad in (None, fixed("e2e5"), fixed("0000"), lambda boards: [], lambda boards: ["e2e4"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                play((bad, player), [[]], cap=1)
        with self.assertRaises(ValueError):
            play((player, player), [[]], cap=0)

    def test_pair_validation(self):
        games = play((fixed("e7e5"), fixed("e7e5")), [["e2e4"]], cap=1)
        for change in (dict(candidate_white=True), dict(line=["d2d4", "e7e5"]), dict(result="1-0")):
            with self.assertRaises(ValueError):
                summarize([games[0], {**games[1], **change}])
        with self.assertRaises(ValueError):
            summarize(games[:1])

    def test_bootstrap_keeps_colors_together_and_requires_complete_games(self):
        games = [dict(opening=i, candidate_white=white, opening_plies=0, line=["e2e4"],
                      result="1-0", reason="CHECKMATE")
                 for white in (True, False) for i in range(64)]
        report = summarize(games)
        self.assertEqual((report["wins"], report["losses"]), (64, 64))
        self.assertEqual(report["paired_bootstrap_95pct"], [.5, .5])
        games[0].update(result="*", reason="PLY_LIMIT")
        report = summarize(games)
        self.assertEqual(report["complete_pairs"], 63)
        self.assertIsNone(report["paired_bootstrap_95pct"])
