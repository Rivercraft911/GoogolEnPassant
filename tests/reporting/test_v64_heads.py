from copy import deepcopy
import os
from pathlib import Path
from unittest import TestCase, skipUnless

from benchmarks.reporting import v64_heads as report


class TestHeadReport(TestCase):
    def test_retain_original_controls(self):
        path = Path(report.__file__).parents[1]/"results/v64-geometry.json"
        old = report.read(report.check(path, report.study.PREVIOUS))
        for keys in (report.study.PRIMARY, (*report.study.PRIMARY, report.study.OPTIONAL)):
            result = deepcopy(old)
            games = result["games"]
            for table in (result["fits"], result["costs"], games["scores"]):
                table.clear()
                table.update({k: k for k in keys})
            for field in ("fits", "costs"):
                result[field].update({k: old[field][k] for k in report.CONTROLS})
            games["scores"].update({k: old["games"]["scores"][k] for k in report.CONTROLS})
            for table in (result["comparisons"], games["direct"], games["changes"]):
                obj = table["128x4"]
                table.clear()
                table.update({k: k for k in keys})
                table.update({"128x4": obj, "128x8-vs-128x4": {}})
            games["attempted"] = 2304 if len(keys) == 2 else 2880
            self.assertIs(report.verify(result, old, keys), result)
            for table, field in ((result["fits"], "reference"), (games["changes"], "128x4"),
                                 (result["costs"], "128x4"), (games, "attempted")):
                obj = table[field]
                table[field] = None
                with self.assertRaises(ValueError):
                    report.verify(result, old, keys)
                table[field] = obj
            del games["direct"]["128x8-vs-128x4"]
            with self.assertRaises(ValueError):
                report.verify(result, old, keys)

    @skipUnless(os.getenv("V64_HEADS_WORK"), "requires local attention players and game logs")
    def test_replay(self):
        work = Path(os.environ["V64_HEADS_WORK"]).resolve()
        root = work/"v64/heads/6411"
        self.assertEqual(report.run(work), report.read(root/"primary.json"))
        if (root/"extended.json").is_file():
            self.assertEqual(report.run(work, extension=True), report.read(root/"extended.json"))
