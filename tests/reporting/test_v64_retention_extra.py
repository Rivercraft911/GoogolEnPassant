import os
from pathlib import Path
from unittest import TestCase, skipUnless

import chess

from benchmarks.reporting import v64_retention_extra as report
from tests.data.test_v64_retention import QUEEN, BISHOP


class LessonExposure(TestCase):
    def test_only_visits_on_the_attacking_turn_count(self):
        for game in (QUEEN, BISHOP):
            board = chess.Board(game["fen"])
            board.push_uci(game["line"][0])
            self.assertFalse(report.reached(game, {"groups": {report.queen.raw_state(
                self.promoted(QUEEN), chess.BLACK): 1}}, set(), {report.data.fp.key(board)}))
        queen, bishop = self.promoted(QUEEN), self.promoted(BISHOP)
        graph = {"groups": {report.queen.raw_state(queen, chess.BLACK): 5}}
        self.assertTrue(report.reached(QUEEN, graph, {5}, set()))
        self.assertTrue(report.reached(BISHOP, graph, set(), {report.data.fp.key(bishop.mirror())}))

    @staticmethod
    def promoted(game):
        board = chess.Board(game["fen"])
        for uci in game["line"][:2]:
            board.push_uci(uci)
        return board

    def test_common_unexposed_starts_require_all_policies_and_seeds(self):
        x = {"queen": [True, True, False]}
        clear = {"queen": [False, False, False]}
        records = {(s, a): (x, clear) for s in report.training.PARENTS for a in report.primary.ARMS}
        totals = dict(starts=3, successes={a: [2, 2] for a in report.primary.ARMS})
        records[6221, "parent"] = x, {"queen": [True, False, False]}
        records[6222, "retainB"] = x, {"queen": [False, True, False]}
        filtered = report.restrict(records, "queen", totals)
        self.assertEqual(filtered["starts"], 1)
        self.assertEqual(filtered["successes"], {a: [0, 0] for a in report.primary.ARMS})
        records[6222, "retainQ"] = x, {"queen": [False, False, True]}
        with self.assertRaisesRegex(ValueError, "No shared"):
            report.restrict(records, "queen", totals)

    @skipUnless(os.environ.get("V64_RETENTION_EXTRA_WORK"), "Requires ordinary development games")
    def test_replay(self):
        work = Path(os.environ["V64_RETENTION_EXTRA_WORK"]).resolve()
        expected = report.read(work / "v64/retention/extra.json")
        self.assertEqual(report.run(work, replay=True), expected)
