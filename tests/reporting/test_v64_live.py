import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.reporting.v64_live import snapshot


class DashboardTest(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dest = self.work/"v64/scale/book-6411-10m"
        self.dest.mkdir(parents=True)

    def data(self, n):
        spec = dict(seed=6411, positions=10_000_000, params=982214, passes=2, size="book")
        curve = [dict(positions=i*500_000, train_s=200) for i in range(1, n+1)]
        (self.dest/"progress.json").write_text(json.dumps(dict(spec=spec, curve=curve)))

    def test_transient_steps_expire(self):
        self.data(2)
        (self.dest/"live.json").write_text(json.dumps(dict(seed=6411, goal=10_000_000,
            phase="training", updated=100, positions=1_111_111)))
        live = snapshot(self.work, now=120)["runs"][0]
        self.assertTrue(live["running"])
        self.assertEqual(live["rate"], 2500)
        self.assertEqual(live["saved"], 1_000_000)
        self.assertEqual(live["rows"], 1_111_111)
        self.assertEqual(snapshot(self.work, now=260)["runs"][0]["rows"], 1_000_000)

    def test_report_is_tied_to_the_checkpoint_and_counts_draws(self):
        self.data(20)
        model = dict(weights_sha256="A")
        raw = json.dumps(model)
        (self.dest/"model.json").write_text(raw)
        (self.dest/"completed.json").write_text(json.dumps(dict(
            model=hashlib.sha256(raw.encode()).hexdigest(), new_visits=10_000_000)))
        self.assertEqual(snapshot(self.work)["runs"][0]["stage"], "finished")
        out = self.work/"v64/scale-eval/book-6411-10m.json"
        out.parent.mkdir()
        score = dict(wins=72, losses=71, draws=48, incomplete=1, attempted=192, completed=191)
        fit = dict(seed=6411, millions=10, weights="A", kl=.17)
        study = dict(role="development", seed=6411, millions=10, fits={"10": fit},
                     games=dict(starts=96, families=50, scores={"10":dict(l1=score, pawn=score)}))
        out.write_text(json.dumps(study))
        self.assertEqual(snapshot(self.work)["runs"][0]["result"]["l1"], [.5, 97/192])
        fit["weights"] = "B"
        out.write_text(json.dumps(study))
        with self.assertRaisesRegex(ValueError, "different fit"):
            snapshot(self.work)
