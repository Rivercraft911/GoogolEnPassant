from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import chess

from benchmarks.reporting import rev2_replay as replay


LOSS = "5k2/6P1/4K3/8/8/8/8/2B5 b - - 0 1"
WIN = "8/8/8/8/8/1k6/2p5/K7 b - - 0 1"
DRAW = "k7/8/8/8/8/8/P7/K7 w - - 0 1"


class ReplayTests(unittest.TestCase):
    def setUp(self):
        lines = dict(mate=dict(FEN="6k1/5P2/6K1/8/8/8/8/8 b - - 0 1", Moves="g8h8 f7f8q"),
                     miss=dict(FEN=chess.STARTING_FEN, Moves="e2e4 e7e5 g1f3 b8c6"))
        mates = {("mate", 1): {"f7f8q", "f7f8r"}}
        self.enterContext(patch.object(replay, "_panels", return_value=(lines, mates, [LOSS, WIN, DRAW])))
        opened = self.enterContext(patch.object(chess.syzygy, "open_tablebase"))
        table = opened.return_value.__enter__.return_value
        table.probe_wdl.side_effect = lambda b: 2 if b.fen() == WIN else 0
        self.report = dict(
            device="cpu", weights_sha256="a" * 64, seed=replay.SEED, starts_sha256=replay.STARTS_SHA256,
            sources=dict(replay.SOURCES),
            puzzles=dict(mate=dict(moves=["f7f8r"], correct=[True], first=True, solved=True),
                         miss=dict(moves=["c7c5", "b8c6"], correct=[False, True], first=False, solved=False)),
            endgames={
                LOSS: dict(line=["f8e8", "g7g8r"], result="1-0", score=0, reason="CHECKMATE",
                           success=False, kind="KBPvK", wdl=0),
                WIN: dict(line=["c2c1q"], result="0-1", score=1, reason="CHECKMATE",
                          success=True, kind="KPvK", wdl=2),
                DRAW: dict(line=["a1b1", "a8b8", "b1a1", "b8a8", "a1b1", "a8b8", "b1a1"],
                           result="1/2-1/2", score=.5, reason="THREEFOLD_REPETITION",
                           success=True, kind="KPvK", wdl=0),
            },
            summary=dict(
                puzzles=dict(total=2, solved=1, first=1, decisions=3),
                endgames=dict(games=3, wins=1, losses=1, draws=1, incomplete=0, start_draws=2,
                              start_wins=1, draws_saved=1, wins_converted=1, seed=replay.SEED, cap=1000,
                              terminations=dict(checkmate=2, threefold_repetition=1))))

    def test_alternate_mate_reference_line_and_claim_by_intention(self):
        result = replay.validate(Path(), self.report)
        self.assertEqual(result, dict(puzzles=dict(mate=True, miss=False), wins={WIN: True},
                                      draws={LOSS: False, DRAW: True}))

    def test_tampering(self):
        for path, bad in (
            (("device",), "gpu"),
            (("sources", "v45/quarantine.jsonl"), "x"),
            (("puzzles", "mate", "moves"), ["f7f8n"]),
            (("puzzles", "miss", "moves"), ["0000", "b8c6"]),
            (("puzzles", "miss", "moves"), ["c7c5"]),
            (("puzzles", "mate", "solved"), 1),
            (("endgames", WIN, "wdl"), 0),
            (("endgames", WIN, "score"), 0),
            (("endgames", WIN, "reason"), "STALEMATE"),
            (("endgames", WIN, "line"), ["c2c8q"]),
            (("endgames", LOSS, "line"), ["f8e8", "g7g8q"]),  # Also mate, wrong seeded reply.
            (("endgames", DRAW, "line"), ["a1b1"]),
            (("endgames", DRAW, "line"), self.report["endgames"][DRAW]["line"] + ["b8a8"]),
            (("summary", "endgames", "draws_saved"), 2),
            (("summary", "puzzles", "first"), 0),
        ):
            with self.subTest(path=path, bad=bad):
                report = deepcopy(self.report)
                target = report
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = bad
                with self.assertRaises(ValueError):
                    replay.validate(Path(), report)

    def test_replacing_a_case_without_changing_counts(self):
        for group in ("puzzles", "endgames"):
            report = deepcopy(self.report)
            report[group]["unexpected"] = report[group].popitem()[1]
            with self.assertRaisesRegex(ValueError, "panel IDs"):
                replay.validate(Path(), report)
