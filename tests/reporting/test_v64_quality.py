from copy import deepcopy
import os
from pathlib import Path
from unittest import TestCase, skipUnless

import chess
import numpy as np

from benchmarks.evaluation import v64_quality as measure
from benchmarks.evaluation.rev2_matches import read
from benchmarks.reporting import v64_quality as report
from gep.board import encode_fen


class ScoreTest(TestCase):
    def test_fresh_actions_and_reused_moves(self):
        slots = {"60": np.array([2, 5, 4, 3])}
        bank = [{0: None, 2: None}, {3: None}, {2: None}, {3: None}]
        self.assertEqual(measure.additional(slots, bank), [1, 2])

    def test_terminal_move_and_wrong_side(self):
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        info = dict(points=1., reason="CHECKMATE", nodes=0)
        self.assertEqual(measure.half_permille(info, board, "f7g7"), 2000)
        with self.assertRaisesRegex(ValueError, "mover"):
            measure.half_permille(dict(info, points=0.), board, "f7g7")
        with self.assertRaisesRegex(ValueError, "terminal"):
            measure.half_permille(info, board, "f7f6")

    def test_join_must_match_original_board_and_uci(self):
        x, c, ep, _ = encode_fen(chess.STARTING_FEN)
        data = dict(x=np.asarray([x]), aux=np.array([[c, ep]]), m=np.array([[[12, 28], [11, 27]]]),
                    legal=np.ones((1, 2), bool), source_row=[42])
        slots = {"l1": np.array([0]), "10": np.array([0])}
        line = dict(nodes=1024, depth=7, wins=10, draws=981, losses=9, points=.5005)
        row = dict(index=0, row=42, choices={"l1": "e2e4", "10": "e2e4"}, grades={"e2e4": [line, line]})
        bank = [{}]
        measure.collect([row], data, slots, bank)
        self.assertEqual(bank, [{0: (1001, 1001)}])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            measure.collect([row], data, slots, bank)
        changed = deepcopy(row)
        changed["choices"]["10"] = "d2d4"
        with self.assertRaisesRegex(ValueError, "Choices"):
            measure.collect([changed], data, slots, [{}])
        row["grades"]["e2e4"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            measure.collect([row], data, slots, [{}])

    def test_shallow_groups_include_reversals_and_keep_third_choices(self):
        slots = {"l1": np.zeros(4, int), "blend": np.array([0, 1, 0, 1]),
                 "archive": np.ones(4, int), "10": np.array([2, 2, 2, 2])}
        grades = {"l1": np.full((4, 2), 1000),
                  "archive": np.array([[1200, 950], [1199, 1300], [800, 800], [750, 1250]]),
                  "10": np.array([[999, 1200], [1200, 1340], [1150, 990], [900, 1200]])}
        grades["blend"] = np.where(slots["blend"][:, None], grades["archive"], grades["l1"])
        groups = report.groups(slots, grades)
        self.assertEqual(groups["archive_kept"]["n"], 1)
        self.assertEqual(groups["archive_kept"]["confirmed"], 0)
        self.assertEqual(groups["archive_kept"]["players"]["10"], dict(l1=0, archive=0, change=.1))
        self.assertEqual(groups["archive_changed"]["n"], 0)
        self.assertEqual(groups["l1_kept"]["confirmed"], 1)
        self.assertEqual(groups["l1_changed"]["confirmed"], 0)
        grades["blend"][0, 0] = 0
        with self.assertRaisesRegex(ValueError, "Identical"):
            report.comparisons(slots, grades, np.array([10, 12, 13, 18]))

    def test_all_cases_contribute_to_primary_difference(self):
        slots = {"l1": np.zeros(4, int), "blend": np.zeros(4, int), "archive": np.zeros(4, int),
                 "10": np.zeros(4, int), "30": np.array([0, 0, 1, 1]), "60": np.array([0, 1, 1, 1])}
        grades = {k: np.stack([col*100, col*200], axis=1) for k, col in slots.items()}
        result = report.comparisons(slots, grades, np.array([11, 12, 13, 14]))["results"]["60-10"]
        self.assertEqual(result["all"]["n"], 4)
        self.assertEqual(result["changed"], 3)
        self.assertEqual(result["all"]["change"], .075)
        self.assertEqual(result["other"]["ci95"], [.1, .1])
        self.assertEqual(result["late"]["change"], .05)
        self.assertEqual(result["shallow"]["change"], .0375)
        self.assertEqual(result["all"]["ci95"], [.025, .1])

    def test_shared_choice_and_distinct_alternatives(self):
        slots = {"l1": np.array([0, 0, 0, 0]), "blend": np.array([0, 1, 1, 1]),
                 "2": np.array([1, 1, 1, 1]), "10": np.array([0, 0, 1, 2])}
        grades = {k: np.stack([v, v*200], axis=1) for k, v in slots.items()}
        groups = report.agreement(slots, grades)
        self.assertEqual(groups["same"]["players"]["10"]["l1"], 1)
        self.assertEqual(groups["same"]["players"]["10"]["blend"], 1)
        self.assertEqual(groups["different"]["players"]["10"],
                         dict(l1=1, blend=1, other=1, gains=.1, costs=0.))
        self.assertEqual(groups["same"]["changes"]["10-2"]["change"], -.1)
        self.assertEqual(groups["different"]["changes"]["10-2"]["change"], 0.)

    @skipUnless(os.getenv("V64_QUALITY_WORK"), "Set V64_QUALITY_WORK for original model and grade replay")
    def test_exact_replay_does_not_run_the_judge_again(self):
        work = Path(os.environ["V64_QUALITY_WORK"]).resolve()
        through = int(os.getenv("V64_QUALITY_THROUGH", "10"))
        path = work/f"v64/scale-eval/book-6411-quality-{through}m.json"
        main, groups = report.run(work, through, split=True)
        self.assertEqual(main, read(path))
        parts = read(path.with_name(f"book-6411-agreement-{through}m.json"))
        self.assertEqual(parts, dict(role="development", quality=report.digest(path), groups=groups))
