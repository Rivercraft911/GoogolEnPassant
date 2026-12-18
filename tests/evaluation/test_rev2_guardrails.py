import json
import unittest
from unittest.mock import Mock, patch

import chess
import numpy as np

from benchmarks.evaluation.rev2_guardrails import (
    endgames, line_placements, panel_player, select_starts, tactics,
)
from gep.board import encode_fen


MATE = dict(original=dict(PuzzleId="mate", FEN="6k1/5P2/6K1/8/8/8/8/8 b - - 0 1",
                          Moves="g8h8 f7f8q"))
OPTIONS = {("mate", 1): {"f7f8q", "f7f8r"}}


class GuardrailTests(unittest.TestCase):
    @patch("benchmarks.evaluation.rev2_guardrails.load")
    def test_panel_uses_same_policy_and_digest_as_matches(self, load):
        predict = Mock(side_effect=lambda batch: [b + 1 for b in batch])
        load.return_value = predict, {"weights_sha256": "published"}
        with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
            panel_player("release", "changed")
        player = panel_player("release", "published")
        self.assertEqual(list(player(list(range(257)))), list(range(1, 258)))
        self.assertEqual([len(c.args[0]) for c in predict.call_args_list], [128, 128, 1])

    def test_all_line_placements_including_other_mate(self):
        x = np.stack(list(line_placements([MATE], OPTIONS)))
        self.assertEqual((x.shape, x.dtype), ((4, 64), np.uint8))
        board = chess.Board(MATE["original"]["FEN"])
        np.testing.assert_array_equal(x[0], encode_fen(board.fen())[0])
        board.push_uci("g8h8")
        np.testing.assert_array_equal(x[1], encode_fen(board.fen())[0])
        board.push_uci("f7f8r")
        np.testing.assert_array_equal(x[2], encode_fen(board.fen())[0])
        self.assertFalse(np.array_equal(x[2], x[3]))

    def test_alternate_mate_and_all_reference_decisions_after_miss(self):
        line = dict(original=dict(PuzzleId="opening", FEN=chess.STARTING_FEN,
                                  Moves="e2e4 e7e5 g1f3 b8c6"))
        moves = iter(["f7f8r", "c7c5", "b8c6"])

        def player(boards):
            return [board.parse_uci(next(moves)) for board in boards]

        summary, cases = tactics(player, [MATE, line], OPTIONS, batch=2)
        self.assertEqual(summary, dict(total=2, first=1, solved=1, decisions=3))
        self.assertTrue(cases["mate"]["solved"])
        self.assertEqual(cases["opening"]["correct"], [False, True])
        self.assertFalse(cases["opening"]["solved"])

    def test_exclude_mirrored_previous_starts(self):
        blocked = "k7/8/8/8/8/8/P7/K6n w - - 0 1"
        other = "8/8/8/8/8/4k3/4P3/Kn6 w - - 0 1"
        rows = [
            dict(kind="KNvKP", wdl=0, fen=chess.Board(blocked).transform(chess.flip_horizontal).fen()),
            dict(kind="KNvKP", wdl=0, fen=other),
            dict(kind="KBPvK", wdl=0, fen="8/8/8/8/8/4k3/4P3/KB6 b - - 0 1"),
            dict(kind="KBPvK", wdl=2, fen="7k/5P2/6K1/8/8/8/8/2B5 w - - 0 1"),
            dict(kind="KNvKP", wdl=2, fen="7k/5P2/6K1/8/8/8/8/2n5 w - - 0 1"),
        ]
        table = Mock()
        values = {r["fen"]: r["wdl"] for r in rows}
        table.probe_wdl.side_effect = lambda board: values[board.fen()]
        fens = select_starts(rows, [encode_fen(blocked)[0]], table, per_group=1)
        self.assertEqual(set(fens), {r["fen"] for r in rows[1:]})

    def test_black_win_and_saved_draw_scored_from_player_side(self):
        table = Mock()
        table.probe_wdl.side_effect = [2, 0]
        fens = ["8/8/8/8/8/1k6/2p5/K7 b - - 0 1", "8/8/8/8/8/4k3/4P3/K7 b - - 0 1"]
        summary, cases = endgames(lambda bs: [bs[0].parse_uci("c2c1q"), bs[1].parse_uci("e3e2")],
                                  fens, table)
        self.assertEqual(summary["incomplete"], 0)
        self.assertEqual([cases[fen]["score"] for fen in fens], [1, .5])
        self.assertTrue(all(case["success"] for case in cases.values()))
        self.assertEqual(json.loads(json.dumps(cases))[fens[0]]["line"], ["c2c1q"])
