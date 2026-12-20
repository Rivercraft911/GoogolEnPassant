import unittest
from copy import deepcopy

import chess

from benchmarks.evaluation.v64_repr_branches import play, step, verify
from benchmarks.reporting.v64_repr_branches import compare, reuse


def sample():
    history = "e2e4 g8f6 g1f3 f6g8 f3g1 g8f6 g1f3 f6g8".split()
    root = chess.Board()
    for uci in history[:2]:
        root.push_uci(uci)
    row = dict(moves=dict(original="g1f3", targeted="d2d4", matched="c2c4"))
    return (row, root, 6, history[2:], "family"), history


class ReplayTest(unittest.TestCase):
    def test_original_cycle_and_caps(self):
        entry, history = sample()

        def policy(white):
            def make_moves(boards):
                moves = []
                for board in boards:
                    self.assertIs(board.turn, white)
                    line = [m.uci() for m in board.move_stack]
                    if line == history[:len(line)]:
                        moves.append(board.parse_uci(history[len(line)]))
                    else:
                        moves.append(next(iter(board.legal_moves)))
                return moves
            return make_moves

        rows, timing = play([entry], [policy(True), policy(False)], lambda: None)
        verify([entry], rows)
        self.assertEqual(rows[0]["matched"]["reason"], "PLY_LIMIT")
        self.assertEqual(timing["book_moves"] + timing["rival_moves"], 15)
        duplicates = reuse({("pawn", 1): [entry, entry]}, {"pawn-1": rows*2}, ["matched"])
        self.assertEqual(duplicates["policy_moves"], 10)
        self.assertGreaterEqual(duplicates["repeats"], 5)
        self.assertEqual(duplicates["changed_on_repeat"], 0)
        self.assertEqual(len(entry[1].move_stack), 2)
        broken = deepcopy(rows)
        broken[0]["targeted"]["line"][0] = "c2c4"
        with self.assertRaisesRegex(ValueError, "first move"):
            verify([entry], broken)
        broken[0]["original"]["line"].pop()
        with self.assertRaisesRegex(ValueError, "reproduce"):
            verify([entry], broken)

    def test_terminal_intervention(self):
        board = chess.Board()
        for uci in "f2f3 e7e5 g2g4".split():
            board.push_uci(uci)
        result = step(board, board.parse_uci("d8h4"), [], 6)
        self.assertEqual(result, dict(result="0-1", reason="CHECKMATE", line=["d8h4"]))

    def test_reject_null_move(self):
        with self.assertRaisesRegex(ValueError, "Invalid move"):
            step(chess.Board(), chess.Move.null(), [], 1)

    def test_paired_bounds_account_for_both_seats_and_caps(self):
        def row(white, target, control):
            def score(result):
                return dict(result=result, line=["a"], reason="PLY_LIMIT" if result == "*" else "test")
            return dict(family="shared", white=white, matched_high=True,
                        original=score("1/2-1/2"), targeted=score(target), matched=score(control))

        result = compare([row(False, "0-1", "1-0"), row(True, "1/2-1/2", "*")])
        self.assertEqual(result["arms"]["targeted"]["wins"], 1)
        self.assertEqual(result["arms"]["matched"]["unfinished"], 1)
        self.assertEqual(result["exactly_one_wins"], 1)
        difference = result["targeted_minus_matched"]
        self.assertEqual(difference["mean"], [.25, .75])
        self.assertEqual(difference["paired_bootstrap_95pct"], [.25, .75])
        self.assertEqual(difference["families"], 1)
