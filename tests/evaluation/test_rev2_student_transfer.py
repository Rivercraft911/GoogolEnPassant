import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import numpy as np

from benchmarks.evaluation import rev2_student_transfer as transfer
from benchmarks.reporting.rev2_pairs import bootstrap


def record(i, l1, bt4, other):
    return dict(game=i, late=bool(i % 2), moves=dict(l1="e2e4", archive_input="d2d4", history="c2c4"),
                grade={"e2e4": dict(points=l1), "d2d4": dict(points=bt4), "c2c4": dict(points=other)})


class TransferTests(unittest.TestCase):
    def test_two_seeds_are_never_two_independent_games(self):
        late = np.array([True, False, True, False])
        delta = np.array([[1., -.25, -.25, 1.], [-1., .25, .25, -1.]])
        result = transfer.paired(delta, late, samples=150)
        for group in ("all", "early", "late"):
            self.assertEqual(result[group]["ci95"], [0., 0.])
        self.assertEqual(result["by_seed"], [.375, -.375])
        delta[0, 0] = .75
        expected = bootstrap(delta.mean(0)[:, None], late, seed=transfer.judge.SEED, samples=400)
        np.testing.assert_equal(transfer.paired(delta, late, samples=400)["all"]["ci95"], expected[0])

    def test_actual_moves_outside_teacher_pair_contribute_and_ties_count(self):
        rows = [record(0, .25, .5, 1.), record(1, .75, .25, .5), record(2, .5, .5, 0.)]
        students = dict(l1_student=np.array([["e2e4"] * 3, ["e2e4"] * 3]),
                        bt4=np.array([["d2d4", "d2d4", "c2c4"], ["c2c4", "e2e4", "d2d4"]]))
        result = transfer.summarize(rows, students, samples=200)
        self.assertEqual(result["games"]["disagree_tied"], 1)
        self.assertEqual(result["students"]["bt4"]["choices"]["all"]["neither"], 2)
        self.assertEqual(result["by_teacher"]["bt4_better"]["switched_to_bt4"], 1)
        self.assertEqual(result["by_teacher"]["bt4_worse"]["switched_to_bt4"], 1)
        self.assertEqual(result["by_teacher"]["all"]["decisions"], 6)
        self.assertEqual(result["bt4_minus_l1_student"]["all"]["games"], 3)
        self.assertEqual(result["bt4_minus_l1_student"]["all"]["change"], 0.)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            transfer.summarize(rows, dict(students, bt4=students["bt4"][:1]), samples=200)
        with self.assertRaisesRegex(ValueError, "repeated"):
            transfer.summarize([rows[0]] * 3, students)

    def test_cache_is_scoped_to_game_and_judge(self):
        board = chess.Board()
        with tempfile.TemporaryDirectory() as tmp, patch.object(transfer.judge, "evaluate") as evaluate:
            evaluate.return_value = dict(points=.6, nodes=4096)
            folder = Path(tmp)

            def get(game, signature="gate"):
                return transfer.extra_score(folder, signature, None, board, game, "e2e4")

            self.assertEqual(get(1), get(1))
            get(2)
            self.assertEqual(evaluate.call_count, 2)
            with self.assertRaisesRegex(ValueError, "cached"):
                get(1, "deeper")
            file = folder / "1-e2e4.json"
            content = json.loads(file.read_text())
            content["grade"]["points"] = .75
            file.write_text(json.dumps(content))
            with self.assertRaisesRegex(ValueError, "cached"):
                get(1)

    def test_guard_invalid_history_group_and_unauthorized_arm(self):
        row = record(0, .25, .5, 1.)
        panel = [dict(game=0, late=False, line=[])]
        self.assertEqual(transfer.replay(panel, [row], lambda: None)[0], chess.Board())
        for bad in (dict(game=3), dict(late=True), dict(line=["0000"])):
            with self.assertRaises(ValueError):
                transfer.replay([dict(panel[0], **bad)], [row], lambda: None)
        with self.assertRaisesRegex(ValueError, "teacher"):
            transfer.checkpoint(Path(), "bt4", 6341, 1, [], "", {}, "test")
