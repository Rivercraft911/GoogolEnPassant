import unittest
from unittest.mock import patch

import chess

from benchmarks.evaluation import v64_repr_history as history
from benchmarks.reporting.v64_repr_history import counts, recheck_counts


def game(white):
    return dict(candidate_white=white, opening_plies=1, reason="THREEFOLD_REPETITION",
                result="1/2-1/2", line="e2e4 g8f6 g1f3 f6g8 f3g1 g8f6 g1f3 f6g8".split())


class HistoryTest(unittest.TestCase):
    def test_same_model_inputs_allow_different_claims(self):
        for white in (True, False):
            first, last, suffix = history.repeated(game(white))
            self.assertEqual(history.signature(first), history.signature(last))
            self.assertNotEqual(first.halfmove_clock, last.halfmove_clock)
            self.assertEqual(len(suffix), 2 if white else 1)
            for uci in suffix:
                first.push_uci(uci)
                last.push_uci(uci)
            self.assertIsNone(first.outcome(claim_draw=True))
            self.assertTrue(last.can_claim_threefold_repetition())

    def test_skip_opening_and_reject_false_draw(self):
        g = game(True)
        g["opening_plies"] = 4
        self.assertIsNone(history.repeated(g))
        g["line"].pop()
        with self.assertRaisesRegex(ValueError, "No final claim"):
            history.repeated(g)

    def test_common_acceptable_move_is_not_a_conflict(self):
        scores = {"a":[1700, 1000], "b":[1650, 1800]}
        result = history.decide([scores, scores], "a")
        self.assertFalse(result["conflict"])
        self.assertTrue(result["played_fell"])
        self.assertTrue(result["high_first_ok"])
        c = counts(dict(checks=[scores, scores], suffix=["a"]))
        self.assertEqual(c["strong_also_good_early"], 1)
        self.assertEqual(c["played_fell_both"], 1)
        self.assertEqual(c["both_good_early"], 1)
        self.assertEqual(c["strong_better_early_05"], 0)
        scores["a"][0] = 1450
        c = counts(dict(checks=[scores, scores], suffix=["a"]))
        self.assertEqual(c["both_good_early"], 0)
        self.assertEqual(c["strong_better_early_10"], 1)

    def test_conflicts_must_preserve_direction(self):
        scores = {"a":[1700, 1000], "b":[1500, 1900]}
        reversed_scores = {"a":[1500, 1900], "b":[1700, 1000]}
        self.assertTrue(history.decide([scores], "a")["conflict"])
        self.assertFalse(history.decide([scores, reversed_scores], "a")["conflict"])
        with self.assertRaisesRegex(ValueError, "clock control"):
            counts(dict(checks=[scores, scores], suffix=["a"]))
        c = counts(dict(checks=[scores, scores], suffix=["a"], no_stack=[scores, reversed_scores]))
        self.assertEqual(c["conflict_both"], 1)
        self.assertEqual(c["conflict_also_without_stack"], 0)
        row = dict(checks=[scores, scores], suffix=["a"], no_stack=[scores, scores])
        review = recheck_counts(row, dict(history=scores, clean=reversed_scores))
        self.assertEqual(review["conflict_all_three"], 1)
        self.assertEqual(review["still_conflict_without_stack"], 0)
        review = recheck_counts(row, dict(history=reversed_scores, clean=scores))
        self.assertEqual(review["conflict_all_three"], 0)
        with self.assertRaisesRegex(ValueError, "Changed moves"):
            history.decide([scores, {"a":[1000, 1000]}], "a")

    def test_grade_all_legal_moves_and_restore_stacks(self):
        first, last, _ = history.repeated(game(False))
        before = [len(b.move_stack) for b in (first, last)]
        with patch.object(history, "guard"), patch.object(history, "grade") as grade:
            grade.side_effect = lambda engine, board, side, nodes: len(board.move_stack)
            scores = history.examine(None, None, [first, last], 10)
        self.assertEqual(before, [len(b.move_stack) for b in (first, last)])
        self.assertEqual(set(scores), {m.uci() for m in first.legal_moves})
        self.assertTrue(all(s == [n+1 for n in before] for s in scores.values()))
        with self.assertRaisesRegex(ValueError, "identical"):
            history.examine(None, None, [first, chess.Board()], 10)
