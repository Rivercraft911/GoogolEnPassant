"""Protect the source game, material and placement split in successful replay."""
from unittest import TestCase

import chess
import numpy as np

from benchmarks.data import v64_retention as study


QUEEN = dict(fen="8/8/8/8/7K/5k2/1p6/8 b - - 0 1", result="0-1",
             wdl=2, line=["b2b1q", "h4h3", "b1h7"])
BISHOP = dict(fen="6K1/8/6k1/8/7b/8/p7/8 b - - 0 1", result="0-1",
              wdl=2, line=["a2a1q", "g8f8", "a1h8"])


class RetentionData(TestCase):
    def test_successful_post_promotion_decision_only(self):
        for extra, game in enumerate((QUEEN, BISHOP)):
            rows = study.candidates(game, bool(extra))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["ply"], 2)
            self.assertEqual(rows[0]["target"], game["line"][2:])
            self.assertEqual(bool(chess.Board(rows[0]["fen"]).bishops), bool(extra))
            self.assertFalse(study.candidates(dict(game, result="1/2-1/2"), bool(extra)))
            with self.assertRaisesRegex(ValueError, "Unverified win"):
                study.candidates(dict(game, line=game["line"][:2]), bool(extra))
            with self.assertRaisesRegex(ValueError, "intended material"):
                study.candidates(game, not extra)

    def test_queen_pool_and_placement_exclusions(self):
        board = chess.Board(study.candidates(QUEEN, False)[0]["fen"])
        graph = {"groups": {study.queen.raw_state(board, board.turn): 114}}
        starts = [dict(fen=g["fen"], bishop=bool(i)) for i, g in enumerate((QUEEN, BISHOP))]

        def select(allowed, deny, repeat=1):
            return study.lessons(graph, allowed, deny, [QUEEN, BISHOP]*repeat, starts*repeat, 6221, repeat)

        records = select({114}, set())
        self.assertEqual(records["retainB"][0]["game"], 1)
        for args in [(set(), set()), ({114}, {study.fp.key(board.mirror())}), ({114}, set(), 2)]:
            with self.assertRaisesRegex(ValueError, "Insufficient winning"):
                select(*args)

    def test_queen_tests_exclude_other_families(self):
        graph = dict(groups=np.array([1, 1, 2, 3, 3]), optimal_a=np.array([4, 100, 7, 8, 9]))
        cases = study.tests(graph, {1, 3}, 2)
        self.assertEqual(cases, study.tests(graph, {3, 1}, 2))
        ids = [row["raw"] for row in cases]
        self.assertIn(0, ids)
        self.assertEqual(set(graph["groups"][ids]), {1, 3})
