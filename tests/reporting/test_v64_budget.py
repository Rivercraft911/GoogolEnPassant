import os
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from benchmarks.reporting import v64_budget as report
from benchmarks.training import v64_budget as study


class BudgetComparison(TestCase):
    def test_charge_labels_once_and_compare_full_updates(self):
        labels = [dict(sha256=str(i), seconds=3.) for i in range(24)]

        def model(n, seconds):
            return SimpleNamespace(row=dict(shards=labels[:n], curve=[dict(train_s=seconds)]*n,
                                            train_s=seconds*n))

        fits = dict(twelve=model(20, 9.), fresh=model(24, 7.))
        prices = report.prices(fits, labels)
        self.assertEqual(prices["players"]["fresh"], dict(total=240., updates=168., labels=72.))
        self.assertTrue(prices["within_five_percent"])
        fits["fresh"] = model(24, 7.5)
        self.assertTrue(report.prices(fits, labels)["within_five_percent"])
        fits["fresh"] = model(24, 8.)
        self.assertFalse(report.prices(fits, labels)["within_five_percent"])
        for changed in (labels[:-1], labels[::-1], [dict(x, seconds=0.) for x in labels]):
            with self.assertRaises(ValueError):
                report.prices(fits, changed)

    def test_reject_repeated_or_incomplete_blocks_before_opening_checkpoint(self):
        shards = [dict(sha256=str(i), rows=500_000) for i in range(24)]
        source = dict(shards=shards[:20], steps=19540)
        for invalid in (shards[1:], shards[::-1], shards[:23]+[shards[1]]):
            with self.assertRaisesRegex(ValueError, "four fresh blocks"):
                study.schedule(source, invalid, None)

    @skipUnless(os.environ.get("V64_BUDGET_INPUTS"), "Requires the local 10M and 30M checkpoints")
    def test_actual_rates_and_state(self):
        work = Path(os.environ["V64_BUDGET_INPUTS"]).resolve()
        control, donor, plan, _ = study.inputs(work)
        spec = plan["spec"]
        self.assertEqual(spec["prefix_blocks"], 18)
        self.assertEqual(spec["steps"], 23448)
        self.assertEqual(spec["share_from"]["steps"], 14655)
        self.assertEqual(spec["shards"][20:], donor.row["shards"][20:24])
        self.assertEqual(spec["share_from"]["model_sha256"], control.sources["metadata"])

    @skipUnless(os.environ.get("V64_BUDGET_WORK"), "Requires completed budget games")
    def test_replay(self):
        work = Path(os.environ["V64_BUDGET_WORK"]).resolve()
        expected = report.read(work/"v64/budget/6411/results.json")
        self.assertEqual(report.run(work), expected)
