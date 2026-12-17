import json
import unittest
from unittest.mock import Mock

import chess

from benchmarks.evaluation.conversion import evaluate


PROMOTE = "7k/5P2/6K1/8/8/8/8/8 w - - 0 1"
CAPTURE = "8/8/8/8/8/4k3/4P3/K7 b - - 0 1"
PAWN = "k7/8/8/8/8/8/P7/K7 w - - 0 1"


class ConversionTests(unittest.TestCase):
    def test_batch_with_terminal_moves_at_cap(self):
        table = Mock()
        table.probe_wdl.side_effect = [2, 2, 0, 0]

        def player(boards):
            self.assertEqual([b.turn for b in boards], [True, True, False, True])
            return list(map(chess.Move.from_uci, ["f7f8r", "f7f8n", "e3e2", "a2a3"]))

        records = []
        result = evaluate(player, [PROMOTE, PROMOTE, CAPTURE, PAWN], table, cap=1, records=records)
        self.assertEqual([g["result"] for g in records], ["1-0", "1/2-1/2", "1/2-1/2", "*"])
        self.assertEqual(records[0]["line"], ["f7f8r"])
        self.assertEqual(records[-1]["reason"], "PLY_LIMIT")
        self.assertEqual(json.loads(json.dumps(result)), dict(
            games=4, cap=1, seed=6001, start_wins=2, start_draws=2,
            wins_converted=1, draws_saved=1, wins=1, draws=2, losses=0,
            incomplete=1, terminations=dict(checkmate=1, insufficient_material=2)))

    def test_opponent_can_mate_after_a_blunder(self):
        table = Mock()
        table.probe_wdl.return_value = 0
        fen = "5k2/6P1/4K3/8/8/8/8/2B5 b - - 0 1"
        result = evaluate(lambda boards: [chess.Move.from_uci("f8e8")], [fen], table, cap=2, seed=6005)
        self.assertEqual(result["terminations"], {"checkmate": 1})
        self.assertEqual(result["losses"], 1)
        self.assertEqual(result["draws_saved"], 0)

    def test_preserves_history_and_claims_by_intended_move(self):
        # Force the opponent to shuttle between a8 and b8 after the first move.
        def score(board):
            if not board.move_stack:
                return 0
            target = chess.B8 if len(board.move_stack) % 4 == 2 else chess.A8
            return -2 if board.king(chess.BLACK) == target else 0

        table = Mock()
        table.probe_wdl.side_effect = score
        histories = []

        def player(boards):
            board, = boards
            histories.append([move.uci() for move in board.move_stack])
            return [board.parse_uci("a1b1" if board.king(chess.WHITE) == chess.A1 else "b1a1")]

        result = evaluate(player, [PAWN], table, cap=7)
        self.assertEqual(histories[-1], ["a1b1", "a8b8", "b1a1", "b8a8", "a1b1", "a8b8"])
        self.assertEqual(result["terminations"], {"threefold_repetition": 1})
        self.assertEqual(result["draws_saved"], 1)

    def test_seeded_ties_and_shrinking_batch(self):
        table = Mock()
        table.probe_wdl.return_value = 0

        def replies(seed):
            seen = []

            def player(boards):
                if len(boards) == 2:
                    return [boards[0].parse_uci("e3e2"), boards[1].parse_uci("a2a3")]
                board, = boards
                seen.append(board.peek())
                return [board.parse_uci("a3a4")]

            result = evaluate(player, [CAPTURE, PAWN], table, cap=3, seed=seed)
            self.assertEqual(result["incomplete"], 1)
            return seen[0]

        self.assertEqual(replies(13), replies(13))
        self.assertGreater(len({replies(i) for i in range(10)}), 1)

    def test_invalid_input_or_player_output(self):
        table = Mock()
        table.probe_wdl.return_value = 0
        for moves in ([], [chess.Move.from_uci("a2a5")]):
            with self.assertRaises(ValueError):
                evaluate(lambda boards: moves, [PAWN], table)
        with self.assertRaises(ValueError):
            evaluate(None, [PAWN.replace("0 1", "1 1")], table)
        with self.assertRaises(ValueError):
            evaluate(None, [PAWN], table, cap=0)
