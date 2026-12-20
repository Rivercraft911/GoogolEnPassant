import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.reporting.v64_live import _game_predictions, snapshot


class DashboardTest(unittest.TestCase):
    def test_early_score_bounds_and_source(self):
        path = self.work/"early.json"
        path.write_bytes(b"receipt")
        out = self.work/"early-games.json"
        self.assertIsNone(_game_predictions(out, path, 6411))
        row = dict(wins=72, losses=71, draws=48, incomplete=1, attempted=192, completed=191,
                   observed_score_bounds=[.5, 97/192],
                   grouped=dict(families=50, paired_bootstrap_95pct=[.43, .59]))
        scores = {m: dict(l1=row, pawn=row) for m in ("2","4","8")}
        forecast = {m: dict(bounds=[.40, .42], family_interval=[.31, .52]) for m in ("10","30","60")}
        forecasts = {k: dict(log_positions=forecast, flat=forecast) for k in ("l1", "pawn")}
        doc = dict(role="development", seed=6411, budgets=[10, 30, 60],
                   early=hashlib.sha256(path.read_bytes()).hexdigest(),
                   games=dict(families=50, starts=96, attempted=1536, scores=scores), forecasts=forecasts)
        out.write_text(json.dumps(doc))
        result = _game_predictions(out, path, 6411)
        self.assertEqual(result["l1"]["scores"]["2"]["bounds"], [.5, 97/192])
        self.assertEqual(result["pawn"]["forecasts"]["log_positions"]["60"], forecast["60"])
        forecast["30"]["bounds"] = [.5, .3]
        out.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "probability"):
            _game_predictions(out, path, 6411)
        path.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Different early match"):
            _game_predictions(out, path, 6411)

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

    def test_stop_or_stale_labeling_keeps_the_last_phase(self):
        (self.dest/"live.json").write_text(json.dumps(dict(seed=6411, goal=10_000_000,
            phase="labeling", updated=100)))
        self.assertTrue(snapshot(self.work, now=110)["runs"][0]["running"])
        for marker in (self.dest/"STOP", self.work/"v64/STOP"):
            marker.touch()
            run = snapshot(self.work, now=110)["runs"][0]
            self.assertEqual((run["running"], run["stage"], run["paused_phase"]),
                             (False, "paused", "labeling"))
            marker.unlink()
        self.assertEqual(snapshot(self.work, now=110)["runs"][0]["stage"], "labeling")
        self.assertEqual(snapshot(self.work, now=161)["runs"][0]["stage"], "paused")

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

    def test_diagnostic_saved_and_finished_are_separate(self):
        def write(path, data):
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(json.dumps(data))
            return hashlib.sha256(path.read_bytes()).hexdigest()

        def diag():
            return snapshot(self.work)["diagnostics"]

        self.assertEqual(diag()["points"][0]["stage"], "planned")
        observed = {}
        for i, m in enumerate((2, 4, 8)):
            folder = self.work/"v64/forks"/f"book-6411-{m}m"
            progress = dict(spec=dict(seed=6411), curve=[dict(positions=m*750_000)])
            write(folder/"donor.json", dict(millions=m, donor=10, progress=progress))
            self.assertEqual(diag()["points"][i]["stage"], "saved")
            progress["spec"]["positions"] = progress["curve"][0]["positions"] = m*1_000_000
            write(folder/"cooldown/progress.json", progress)
            self.assertEqual(diag()["points"][i]["stage"], "checkpoint")
            meta = write(folder/"cooldown/model.json", dict(positions=m*1_000_000))
            done = write(folder/"finished.json", dict(new_visits=m*250_000, model=meta))
            self.assertEqual(diag()["points"][i]["stage"], "finished")
            observed[str(m)] = dict(millions=m, seed=6411, kl=.3-m*.01, completion=done)
        self.assertEqual(sum(x["visits"] for x in diag()["points"]), 3_500_000)
        self.assertEqual(diag()["forecasts"], {})
        values = {str(m): 1/m for m in (10, 30, 60, 180)}
        data = dict(seed=6411, role="development", panel=dict(panel="v59", boards=8192),
                    observed=observed, early=dict(free=None, zero=dict(forecast=values)),
                    previous={"v63_0.5": values})
        file = self.work/"v64/scale-eval/book-6411-early.json"
        write(file, data)
        self.assertEqual(diag()["forecasts"], {"zero": values, "v63_0.5": values})
        self.assertAlmostEqual(diag()["points"][1]["kl"], .26)
        data["observed"]["4"]["completion"] = "stale"
        write(file, data)
        with self.assertRaisesRegex(ValueError, "Diagnostic result"):
            diag()
