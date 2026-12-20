from pathlib import Path
import tempfile
import unittest

import chess
import numpy as np

from benchmarks.data import v64_correct as data
from benchmarks.evaluation import v64_correct as grades


class CorrectionInputs(unittest.TestCase):
    def test_ignored_scores_and_tied_archive_rows_are_not_mistakes(self):
        scores = np.array([[.2, .7], [.3, .6], [-1., .8], [.51, .56], [.2, .2]])
        teacher = np.tile([.75, .25], (len(scores), 1))
        target = teacher.copy()
        target[1] = [.4, .6]
        masks = data.flags(scores, teacher, target)
        for name, row in (("persistent", 0), ("recovered", 1), ("small", 3)):
            np.testing.assert_array_equal(np.flatnonzero(masks[name]), [row])

    def test_controls_come_from_the_original_strata(self):
        i = np.arange(4096)
        groups = dict(persistent=i < 512, recovered=(512 <= i) & (i < 2048), small=i >= 2048)
        ids, masks = data.sample_rows(groups, 0)
        self.assertEqual(len(ids), len(set(ids)))
        for name in groups:
            self.assertTrue(groups[name][ids[masks[name]]].all())
            self.assertEqual(masks[name].sum(), 512)
        self.assertEqual(masks["uniform"].sum(), 1024)
        np.testing.assert_array_equal(data.sample_rows(groups, 0)[0], ids)

    def test_placement_exposure_ignores_castling_and_color_and_file(self):
        x = np.zeros((4, 64), np.uint8)
        x[0, 0], x[1, 7], x[2, 56], x[3, 4] = 1, 1, 7, 2
        aux = np.zeros((4, 2), np.uint8)
        aux[2, 0] = 1
        keys = data.families(x, aux)
        np.testing.assert_array_equal(data.exposed(keys[:1], keys), [True, True, True, False])

    def test_guard_honors_both_campaign_stops(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            for directory in ("v63/control", "v64"):
                folder = work/directory
                folder.mkdir(parents=True)
                (folder/"STOP").touch()
                with self.assertRaises(SystemExit):
                    data.guard(work)
                (folder/"STOP").unlink()
                data.guard(work)

    def test_terminal_move_uses_mover_perspective_without_engine(self):
        board = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
        for uci, value in (("g6g7", 1.), ("g6f7", .5)):
            result = grades.grade_child(None, board, chess.Move.from_uci(uci), 4096)
            self.assertEqual(result["points"], value)
            self.assertEqual(result["nodes"], 0)
        self.assertEqual(board.ply(), 0)
        with self.assertRaises(ValueError):
            grades.grade_child(None, board, chess.Move.from_uci("g6a1"), 4096)


class CorrectionReport(unittest.TestCase):
    def test_gap_cutoff_counts_equal_one_tenth_but_rejects_reversals(self):
        from benchmarks.reporting.v64_correct_audit import stable, summary
        delta = np.array([[.3-.2, .5-.4], [.1, -.1], [.095, .1], [.4, 0.]])
        np.testing.assert_array_equal(stable(delta), [True, False, False, False])
        report = summary(delta)
        self.assertEqual(report["first_10pp_reversed"], 1)
        self.assertEqual(report["both_at_least_10pp"], 1)
        self.assertEqual(report["ties"], 1)

    def test_grade_matches_mover_wdl(self):
        from benchmarks.reporting.v64_correct_audit import score
        record = dict(wins=100, draws=300, losses=600, nodes=1000, points=.25)
        self.assertEqual(score(record), .25)
        with self.assertRaises(ValueError):
            score(dict(record, points=.75))
