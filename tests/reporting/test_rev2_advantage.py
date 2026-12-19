import unittest
from collections import Counter

import chess
import numpy as np

from benchmarks.reporting import rev2_advantage as study


class BaselineCheck(unittest.TestCase):
    def test_two_choices_and_a_padded_slot(self):
        logits = np.array([[0., 0., -np.inf], [np.log(3)*.65, 0., -np.inf]])
        data = (logits, np.array([.9, .6]), np.array([0, 1]), np.array([1., 0.]))
        rows, flips = study.errors(*data, np.array([.01, .90]))
        self.assertEqual(flips, 0)
        np.testing.assert_allclose(rows, [[.25, .01, .125, .005], [.25, .36, .28125, .405]])
        self.assertEqual(study.errors(*data, np.array([.5000001, .90]))[1], 1)
        with self.assertRaisesRegex(ValueError, "sampling interval"):
            study.errors(*data, np.array([.8, .90]))
        logits[0, 0] = -np.inf
        with self.assertRaisesRegex(ValueError, "eligible"):
            study.errors(*data, np.array([.01, .90]))

    def test_mover_is_black_and_initial_proposal_is_skipped(self):
        case = dict(line=["e2e4"], game=36, moves=["e7e5", "c7c5"])
        branches = []
        for move in case["moves"]:
            seq = [move, "g1f3", "b8c6"]
            branches.append([dict(moves=seq, result="0-1"), dict(moves=seq, result="1/2-1/2")])
        record = dict(game=36, branches=branches, points=[[1., .5], [1., .5]])
        totals = Counter()
        rows = list(study.decisions(case, record, totals))
        self.assertEqual([r[3] for r in rows], [1., .5, 1., .5])
        for k, board, move, _, _ in rows:
            self.assertEqual(k, 0)
            self.assertEqual(board.turn, chess.BLACK)
            self.assertEqual(move, "b8c6")
            board.parse_uci(move)
        self.assertEqual(rows[0][4], rows[2][4])
        self.assertEqual(totals["finished"], 8)
        record["points"][0][0] = 0.
        with self.assertRaisesRegex(ValueError, "Wrong side"):
            list(study.decisions(case, record, Counter()))

    def test_pool_eligible_turns_and_resample_games(self):
        rows = np.tile([1, .25, .15, .08, .02], (64, 3, 1))
        rows[:8, 2] = 0.
        late = np.arange(len(rows)) < 32
        data = study.summarize(rows, late, lambda: None, draws=129)
        self.assertEqual(data["all"]["decisions"], 184)
        self.assertEqual(data["30"]["sources"], 56)
        self.assertAlmostEqual(data["all"]["prediction"]["reduction"], .4)
        np.testing.assert_allclose(data["all"]["gradient"]["ci95"], [.75, .75])
        rows[0, 0, 0] = 5.
        with self.assertRaisesRegex(ValueError, "complete"):
            study.summarize(rows, late, lambda: None, draws=129)
