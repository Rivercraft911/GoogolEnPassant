import unittest
from unittest.mock import patch

import chess
import numpy as np

from benchmarks.reporting import rev2_late as test


class LateControl(unittest.TestCase):
    def test_rival_switch_and_ties(self):
        # Slot 0 gains on the first rival and loses on the second.
        t = np.zeros((1, 4, 2, 2))
        t[:, :, 0, 0] = 1
        t[:, :, 1, 1] = .5
        r = test.score(t, [0])
        self.assertEqual((r["points"], r["changed"], r["tied"]), (-.25, 1, 0))
        self.assertFalse(r["positive"])
        self.assertEqual(r, test.score(t[:, :, ::-1], [1]))
        t[:, :, 1, 1] = 0
        s = test.score(t, [0])
        self.assertEqual((s["points"], s["changed"], s["tied"]), (0., 1, 1))
        self.assertFalse(s["positive"])

    def test_one_resampling_unit_per_game(self):
        t = np.zeros((2, 4, 2, 2))
        t[0, :, 1] = 1.
        r = test.score(t, [1, 0])
        self.assertEqual(r["points"], .5)
        self.assertEqual(r["ci95"], [0., 1.])
        self.assertFalse(r["positive"])
        self.assertTrue(test.score(t[:1], [1])["positive"])
        self.assertEqual(test.score(t[:1], [0])["points"], 0.)
        self.assertEqual(test.score(t, [1, 0]), r)

    def test_reject_unfinished_or_partial(self):
        t = np.zeros((2, 4, 2, 2))
        for trial, slots in [(t, [1, 2]), (t[:, :3], [0, 1]), (t, [0]), (t + np.nan, [0, 0])]:
            with self.assertRaises(ValueError):
                test.score(trial, slots)

    def test_observe_only_late_boards(self):
        players = [chess.Board(), chess.Board("7k/8/8/8/8/8/8/KR6 w - - 0 1")]
        expected = [next(iter(b.legal_moves)) for b in players]
        log = {}
        pick = test.observed(lambda _: iter(expected), log)
        self.assertEqual(pick(players), expected)
        self.assertEqual(log, {(): expected[1].uci()})
        with self.assertRaises(ValueError):
            pick(players)

    def test_discard_selected_agreed_and_unscreened(self):
        games = [dict(game=i, line=[str(i)]) for i in range(5)]
        a = {(str(i),): "a1a2" for i in range(4)}
        b = {k: "a1b1" for k in a}
        b["1",] = "a1a2"
        with patch.object(test, "EXPECTED", 2):
            result = test.unused(games, [games[0]], a, b)
            self.assertEqual([r["game"] for r in result], [2, 3])
            self.assertTrue(all(r["moves"][r["student"]] == "a1a2" for r in result))
            with self.assertRaises(ValueError):
                test.unused(games, [games[0], games[2]], a, b)
            with self.assertRaises(ValueError):
                test.unused(games, [games[0]], a, {})


if __name__ == "__main__":
    unittest.main()
