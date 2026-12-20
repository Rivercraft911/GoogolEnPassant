import os
from pathlib import Path
from unittest import TestCase, skipUnless

import numpy as np

from benchmarks.reporting import v64_attention as report


class AttentionCheck(TestCase):
    def test_seed_budget_and_order(self):
        x = dict(shards=["a", "b"], positions=2_000_000, steps=3908, passes=2, blend=.8, warmup=256,
                 batch=512, precision="bf16", seed=6412, params=982214, weights_sha256="a",
                 curve=[dict(order="a"), dict(order="b")])
        y = dict(x, params=997958, weights_sha256="b")
        report.check_pair(x, y, "replication")
        for change in (dict(positions=10_000_000), dict(seed=6411), dict(passes=3), dict(blend=.6),
                       dict(weights_sha256="a"), dict(curve=x["curve"][::-1])):
            with self.assertRaises(ValueError):
                report.check_pair(x, dict(y, **change), "replication")
        with self.assertRaises(ValueError):
            report.check_pair(x, y, "longer")

    def test_pair_families_before_bootstrap(self):
        keys = ["direct", "six-l1", "six-pawn", "twelve-l1", "twelve-pawn"]
        a = {k: np.array([[[1., 1.], [0., 0.]]]) for k in keys}
        b = {k: 1.-v for k, v in a.items()}
        result = report.pooled(a, b, [1, 2])
        self.assertEqual(result["scores"]["direct"]["paired_bootstrap_95pct"], [.5, .5])
        self.assertEqual(result["changes"]["l1"]["paired_bootstrap_95pct"], [0., 0.])
        b["six-pawn"] = np.array([[[0., 1.], [0., 1.]]])
        uncertain = report.pooled(a, b, [1, 2])
        self.assertEqual(uncertain["changes"]["pawn"]["bounds"], [-.25, .25])
        b["direct"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            report.pooled(a, b, [1, 2])
        with self.assertRaises(ValueError):
            report.pooled(a, {}, [1, 2])

    @skipUnless(os.environ.get("V64_ATTENTION_WORK"), "Requires the three SSD comparisons")
    def test_all_completed(self):
        work = Path(os.environ["V64_ATTENTION_WORK"]).resolve()
        root = work/"v64/attention"
        result = report.run(work, "longer")
        self.assertEqual(result, report.read(root/"longer.json"))
        self.assertEqual(result["trials"]["original"], report.read(root/"original.json")["trials"]["original"])
        self.assertEqual(result["pooled_2m"], report.read(root/"replication.json")["pooled_2m"])
        self.assertEqual(sum(t["games"]["attempted"] for t in result["trials"].values()), 9600)
