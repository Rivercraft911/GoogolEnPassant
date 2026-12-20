import os
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from benchmarks.reporting import v64_recovery as study


class RecoveryTest(TestCase):
    def setUp(self):
        self.cases = {"l1": [1, 0, 0, 1, 0], "pawn": [0, 1, 0, 1, 0],
                      10: [1, 1, 0, 0, 0], 30: [0, 1, 1, 1, 0], 60: [1, 0, 1, 1, 1]}

    def test_students_on_teacher_failures(self):
        result = study.breakdown(self.cases, 5)
        self.assertEqual(result["both_missed"], 2)
        self.assertEqual(result["students"]["30"]["missed_by_both"], 1)
        self.assertEqual(result["students"]["30"]["l1"],
                         dict(both=1, book_only=2, rival_only=1, neither=1))
        self.assertEqual(result["students"]["30"]["pawn"],
                         dict(both=2, book_only=1, rival_only=0, neither=2))
        self.assertEqual(set(result["changes"]), {"30m-10m", "60m-10m", "60m-30m"})
        delta = result["changes"]["30m-10m"]
        self.assertEqual(delta["all"]["change"], .2)
        self.assertEqual(delta["all"]["retained"], 1)
        self.assertEqual(delta["l1_missed"]["gained"], 1)
        self.assertEqual(delta["l1_missed"]["lost"], 0)
        self.assertEqual(delta["l1_missed"]["change"], 1/3)
        self.assertEqual(delta["l1_solved"]["change"], 0)
        self.assertEqual(delta["l1_solved"]["lost"], 1)
        self.assertEqual(study.breakdown(self.cases, 5), result)

    def test_degenerate_subsets(self):
        self.cases["l1"] = [1]*5
        self.assertIsNone(study.breakdown(self.cases, 5)["changes"]["30m-10m"]["l1_missed"])
        yes = np.ones(5, dtype=bool)
        self.assertEqual(study.difference(yes, yes)["ci95"], [0., 0.])
        self.assertEqual(study.difference(~yes, yes)["ci95"], [1., 1.])
        self.assertEqual(study.difference(yes, ~yes)["ci95"], [-1., -1.])

    def test_puzzle_partition(self):
        cases = {name: dict(puzzles=row, wins=row, draws=row) for name, row in self.cases.items()}
        puzzles = [{"Moves": "a b "*n} for n in (2, 5, 3, 7, 1)]
        with patch.dict(study.panels.COUNTS, puzzles=5, wins=5, draws=5):
            out = study.describe(cases, puzzles)
            self.assertEqual(out["puzzles_four_plus"]["n"], 2)
            self.assertEqual(out["puzzles_four_plus"]["students"]["30"]["solved"], 2)
            self.assertEqual(out["puzzles_1"]["students"]["60"]["solved"], 1)
            self.assertEqual(out["puzzles"]["n"], 5)
            puzzles[2]["Moves"] += "c"
            with self.assertRaisesRegex(ValueError, "solver turns"):
                study.describe(cases, puzzles)

    def test_invalid_case_flags(self):
        for row in ([True], [0, 0, .4, 1, 1], [0, 1, 0, 1, np.nan], [[0, 1, 0, 1, 0]]):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "panel"):
                study.breakdown({**self.cases, "pawn": row}, 5)
        with self.assertRaisesRegex(ValueError, "paired"):
            study.difference(np.zeros(4, bool), np.zeros(2, bool))

    @skipUnless(os.getenv("V64_SERIES_WORK"), "Set V64_SERIES_WORK for local case replay")
    def test_saved_panels(self):
        work = Path(os.environ["V64_SERIES_WORK"]).resolve()
        for m in study.SCHEDULES:
            path = work/f"v64/scale-eval/book-6411-recovery-{m}m.json"
            if m > 10 and not path.is_file():
                break
            with self.subTest(through=m):
                data = study.run(work, m)
                self.assertEqual(data, study.read(path))
                for panel in data["outcomes"].values():
                    for scores in panel["students"].values():
                        for rival in ("l1", "pawn"):
                            table = scores[rival]
                            self.assertEqual(sum(table.values()), panel["n"])
                            self.assertEqual(table["both"]+table["book_only"], scores["solved"])
                            self.assertEqual(table["both"]+table["rival_only"], panel[rival])
