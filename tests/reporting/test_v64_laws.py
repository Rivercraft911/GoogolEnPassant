import os
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from benchmarks.reporting import v64_laws as study


class LawTest(TestCase):
    @skipUnless(os.getenv("V64_SERIES_WORK"), "Set V64_SERIES_WORK for local endpoint replay")
    def test_production_receipts_and_early_pairing(self):
        work = Path(os.environ["V64_SERIES_WORK"]).resolve()
        for budget in study.BUDGETS:
            path = work/"v64/scale-eval"/f"book-6411-laws-{budget}m.json"
            if budget > 10 and not path.is_file():
                break
            with self.subTest(millions=budget):
                row = study.run(work, 6411, budget)
                self.assertEqual(row, study.read(path))
                self.assertEqual(len(row["change_from_early"]), 3*(study.BUDGETS.index(budget)+1))
                for name, changes in row["change_from_early"].items():
                    mark, early = (part.removesuffix("m") for part in name.split("-"))
                    for rival, data in changes.items():
                        a, b = row["games"]["scores"][mark][rival]["observed_score_bounds"]
                        p, q = row["early_games"]["games"]["scores"][early][rival]["observed_score_bounds"]
                        self.assertAlmostEqual(data["bounds"][0], a-q)
                        self.assertAlmostEqual(data["bounds"][1], b-p)

    def test_early_match_predictions(self):
        def observed(a, b):
            return {k: dict(observed_score_bounds=[a, b]) for k in ("l1", "pawn")}
        forecasts = {k: {method: {"10": dict(bounds=[.125, .25]), "30": dict(bounds=[.5, .625])}
                         for method in ("flat", "log_positions")} for k in ("l1", "pawn")}
        games = {"10": observed(.375, .5), "30": observed(.375, .5)}
        first = study.score_errors(games, forecasts)["l1"]["flat"]
        self.assertEqual(first["errors"]["10"]["absolute_pp"], [12.5, 37.5])
        self.assertEqual(first["errors"]["30"]["absolute_pp"], [0., 25.])
        self.assertEqual(first["mean_absolute_pp"], [6.25, 31.25])
        games["10"] = observed(.5, .25)
        with self.assertRaises(ValueError):
            study.score_errors(games, forecasts)
        with self.assertRaises(ValueError):
            study.score_errors({"10": observed(.5, .5)}, {"l1": forecasts["l1"]})

    def test_constant_elasticity_and_forecast_errors(self):
        series = {2: .8, 4: .4, 10: .16, 60: .16/6}
        for step in study.scaling(series).values():
            self.assertAlmostEqual(step["effective_exponent"], 1)
            self.assertAlmostEqual(step["implied_drop_per_doubling"], .5)
        self.assertLess(study.scaling({10: .2, 30: .21})["10m-30m"]["effective_exponent"], 0)
        curve = {"10": .15, "30": .14, "180": .12}
        errors = study.forecast_errors({10: .16, 30: .12}, {"a": curve})["a"]
        self.assertAlmostEqual(errors["mean_absolute"], .015)
        self.assertAlmostEqual(errors["errors"]["30"]["observed_minus_predicted"], -.02)
        self.assertEqual(errors["at_180m"], .12)
        for n in (float("nan"), 0, -1):
            with self.assertRaises(ValueError):
                study.forecast_errors({10: n}, {"a": curve})
            with self.assertRaises(ValueError):
                study.scaling({10: n, 30: .12})

    def test_costs_exclude_shared_training_and_labels(self):
        def model(n, previous=0):
            visits = [dict(positions=500_000*(i+1), train_s=180) for i in range(n*2)]
            return SimpleNamespace(row=dict(positions=1_000_000*n, curve=visits,
                                            share_from=dict(positions=750_000*previous)))
        main = {10: model(10), 30: model(30, 10), 60: model(60, 30)}
        forks = {m: model(m) for m in (2, 4, 8)}
        cache = dict(shards=[dict(seconds=90, preparation_s=94, rows=500_000)]*120)
        costs = study.budget_costs(main, forks, cache)
        self.assertEqual(costs["visits"], 73_500_000)
        self.assertEqual(costs["independent_visits"], 114_000_000)
        self.assertEqual(costs["saved_visits"], 40_500_000)
        self.assertEqual(costs["training_s"], 147*180)
        self.assertEqual(costs["teacher_s"], 120*90)
        self.assertEqual(costs["labeled"], 60_000_000)
        with self.assertRaises(ValueError):
            study.budget_costs({10: model(10), 60: model(60, 30)}, forks, cache)
        with self.assertRaises(ValueError):
            study.budget_costs(main, forks, dict(shards=cache["shards"][:60]))

    def test_capped_and_direct_games(self):
        grouping = dict(families=50, paired_bootstrap_95pct=[.4, .6])
        row = dict(wins=80, draws=32, losses=79, incomplete=1, score=None,
                   observed_score_bounds=[.5, 97/192], attempted=192, completed=191, grouped=grouping)
        fixed = dict(l1=row, pawn=row)
        games = dict(starts=96, families=50, group_plies=4, cap=320, scores={"10": fixed, "30": fixed},
                     direct={"30m-10m": row}, changes={"30m-10m": {}},
                     attempted=960, completed=955, incomplete=5)
        study.verify_games(games, [10, 30])
        for field in (dict(families=96), dict(attempted=1344), dict(direct={}), dict(changes={})):
            with self.assertRaises(ValueError):
                study.verify_games({**games, **field}, [10, 30])
        with self.assertRaises(ValueError):
            study.check_match(dict(row, score=.5))
