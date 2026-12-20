import os
from pathlib import Path
from unittest import TestCase, skipUnless

from benchmarks.reporting import v64_suites as study


class SuiteTests(TestCase):
    def test_keep_interleaved_groups_and_both_colors(self):
        labels = ["realistic", "balanced", "chaotic", "balanced"]
        families = ["a", "a", "b", "a"]
        counts = dict(realistic=1, chaotic=1, balanced=2)
        ids = study.subsets(labels, families, counts)
        self.assertEqual(ids["balanced"], [1, 3])
        data = [dict(opening=i, candidate_white=j == 0, result=result, reason="test")
                for i, results in enumerate([("1-0", "0-1"), ("0-1", "0-1"), ("0-1", "1-0"),
                                              ("1/2-1/2", "*")])
                for j, result in enumerate(results)]
        row = study.scores(data, ids["balanced"], families)
        self.assertEqual(row["games"], 4)
        self.assertEqual(row["grouped"]["families"], 1)
        self.assertEqual(row["observed_score_bounds"], [.375, .625])
        self.assertEqual(row["grouped"]["paired_bootstrap_95pct"], [.375, .625])
        self.assertEqual([row[k] for k in ("wins", "draws", "losses", "incomplete")], [1]*4)
        for bad in ([], [1, 1], [0, 4], [-1]):
            with self.assertRaises(ValueError):
                study.scores(data, bad, families)
        data[2]["candidate_white"] = False
        with self.assertRaises(ValueError):
            study.scores(data, ids["balanced"], families)
        with self.assertRaises(ValueError):
            study.subsets(labels, families[:-1], counts)
        with self.assertRaises(ValueError):
            study.subsets(["other"]+labels[1:], families, counts)

    @skipUnless(os.getenv("V64_SUITE_WORK"), "Set V64_SUITE_WORK to replay the original games")
    def test_full_history_and_counts(self):
        work = Path(os.environ["V64_SUITE_WORK"]).resolve()
        root = work/"v64/scale-eval"
        for n in (30, 60):
            out = root/f"book-6411-suites-{n}m.json"
            if n == 60 and not out.exists():
                break
            report = study.run(work, n)
            self.assertEqual(report, study.games.read(out))
            pooled = study.games.read(root/f"book-6411-{n}m.json")["games"]
            groups = list(report["suites"].values())
            self.assertEqual([s["families"] for s in groups], [17, 5, 32])
            for k in ("wins", "draws", "losses", "incomplete"):
                for pair, row in pooled["direct"].items():
                    self.assertEqual(sum(s["direct"][pair][k] for s in groups), row[k])
                for m, matches in pooled["scores"].items():
                    for rival, row in matches.items():
                        self.assertEqual(sum(s["scores"][m][rival][k] for s in groups), row[k])
