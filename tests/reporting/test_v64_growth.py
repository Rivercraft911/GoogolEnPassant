import copy
from pathlib import Path
import unittest

from benchmarks.evaluation.v64_endpoints import Fit
from benchmarks.reporting.v64_growth import costs


class CostTest(unittest.TestCase):
    def setUp(self):
        self.chunks = [dict(sha256=str(i), rows=500_000, seconds=90.) for i in range(23)]
        self.fits = {}
        for key, n in (("control", 20), ("matched", 20), ("extra", 23)):
            events = []
            for i in range(n):
                if key == "control":
                    events.append(dict(train_s=180.))
                elif i < 12:
                    events.append(dict(passes=1, train_s=112.5))
                else:
                    events.append(dict(passes=2, train_s=180.))
            meta = dict(positions=n*500_000, shards=copy.deepcopy(self.chunks[:n]), curve=events)
            self.fits[key] = Fit(Path(key), meta, {})

    def test_cost_per_fit_and_incremental_computation(self):
        data = costs(self.fits, self.chunks)
        table = data["standalone"]
        self.assertEqual(table["extra"]["positions"], 11_500_000)
        self.assertEqual(table["control"]["block_applications"], 80_000_000)
        self.assertEqual(table["matched"]["block_applications"], 56_000_000)
        self.assertEqual(table["extra"]["block_applications"], 68_000_000)
        self.assertEqual(table["extra"]["relative_cost"], 1.)
        self.assertTrue(table["extra"]["within_five_percent"])
        self.assertFalse(table["matched"]["within_five_percent"])
        self.assertEqual(data["extra_training_s"], 12*112.5+19*180.)
        self.assertEqual(data["extra_visits"], 15_500_000)
        self.assertEqual(data["extra_labels"], 0)
        self.fits["extra"].row["curve"][-1]["train_s"] = 500.
        self.assertFalse(costs(self.fits, self.chunks)["standalone"]["extra"]["within_five_percent"])

    def test_bad_times_missing_data_or_unrelated_runs(self):
        for i, item in ((0, dict(passes=1, train_s=95.)), (-1, dict(passes=2, train_s=float("nan"))),
                        (5, dict(passes=3, train_s=80.)), (-1, dict(passes=2, train_s=0.))):
            old = copy.deepcopy(self.fits)
            old["extra"].row["curve"][i] = item
            with self.assertRaises(ValueError):
                costs(old, self.chunks)
        with self.assertRaises(ValueError):
            costs(self.fits, self.chunks[:-1])
        self.chunks[7]["sha256"] = "changed"
        with self.assertRaises(ValueError):
            costs(self.fits, self.chunks)
