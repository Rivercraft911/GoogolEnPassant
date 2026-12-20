import os
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import mlx.core as mx
import numpy as np

from benchmarks.reporting import v64_late as study


class LatePassTest(TestCase):
    def setUp(self):
        self.source = dict(seed=6411, size="book", variant="echo", passes=2, steps=117240, positions=60_000_000,
                           optimizer="muon", batch=512, warmup=256, precision="bf16", blend=.8, params=982214,
                           prefix_blocks=90, share_from=dict(positions=22_500_000),
                           shards=[{"rows": 500000} for _ in range(120)])
        records = [dict(positions=i*500_000, step=i*977) for i in range(1, 121)]
        records[89]["prefix_state_sha256"] = "45M"
        self.player = SimpleNamespace(row=dict(**self.source, curve=records), sources={"metadata": "60M"})

    def test_boundary_uses_the_actual_state_and_keeps_the_original_intact(self):
        plan = study.fit.schedule(self.player, self.source)
        self.assertEqual(plan["share_from"], dict(model_sha256="60M", state_sha256="45M",
                                                   positions=45_000_000, steps=87930))
        self.assertEqual(plan["steps"]-plan["share_from"]["steps"], 29310)
        self.assertEqual(self.source["share_from"]["positions"], 22_500_000)
        self.assertEqual(plan["passes"], 3)
        for update in (dict(blend=1), dict(steps=117239), dict(warmup=500), dict(passes=3),
                       dict(prefix_blocks=45), dict(seed=6412)):
            with self.assertRaises(ValueError):
                study.fit.schedule(self.player, dict(self.source, **update))
        self.player.row["curve"][89]["step"] -= 1
        with self.assertRaises(ValueError):
            study.fit.schedule(self.player, self.source)

    def test_effect_intervals_preserve_paired_unfinished_games(self):
        f = list(range(320))
        rows = {k: np.full((1, 320, 2), .5) for k in ("direct", "control-l1", "control-pawn", "late-l1",
                                                       "late-pawn")}
        rows["control-l1"][:] = [0, .5]
        rows["late-l1"][:] = [.25, .75]
        values, effects = study.effects(rows, f)
        self.assertEqual(effects["l1"]["bounds"], [-.25, .75])
        self.assertEqual(effects["pawn"]["bounds"], [0, 0])
        self.assertEqual(values["l1"][0, 0].tolist(), [-.25, .75])
        rows["late-l1"][:] = [.75, 1.]
        other, _ = study.effects(rows, f)
        self.assertEqual(study.paired_change(other["l1"], values["l1"], f)["bounds"], [-.5, 1.25])
        for bad in (np.zeros((320, 2)), np.full((1, 320, 2), 2.), np.full((1, 320, 2), np.nan)):
            with self.assertRaises(ValueError):
                study.effects(dict(rows, direct=bad), f)
        with self.assertRaises(ValueError):
            study.effects(rows, [0]*320)

    @skipUnless(os.getenv("V64_LATE_INPUTS"), "Requires saved 45M training state and 10M pair")
    def test_real_restore_and_prior_players(self):
        work = Path(os.environ["V64_LATE_INPUTS"]).resolve()
        with mx.stream(mx.cpu):
            control, spec, plan = study.fit.inputs(work)
            self.assertEqual(study.fit.rehearsal(control, spec), dict(weights=982214, passes=3, step=87930))
            self.assertEqual(plan["split"]["positions"], 45_000_000)
            prior = study.previous.cohort(work, "depth", study.read(study.RESULTS/"v64-depth.json"))
            games = study.read(study.RESULTS/"v64-depth-games.json")
            self.assertEqual(games["fits"], {k: v.identity() for k, v in prior.items()})
            self.assertEqual([r["order"] for r in prior["control"].row["curve"]],
                             [r["order"] for r in control.row["curve"][:20]])

    @skipUnless(os.getenv("V64_LATE_WORK"), "Requires completed 60M third-pass comparison")
    def test_replay(self):
        work = Path(os.environ["V64_LATE_WORK"]).resolve()
        actual = study.run(work)
        self.assertEqual(study.read(work/"v64/scale-eval/book-6411-late.json"), actual)
        self.assertEqual(actual["costs"]["late"]["new_visits"], 15_000_000)
        self.assertEqual(actual["puzzle_groups"]["missed"]["n"], 1915)
        for mark in ("10", "60"):
            data = actual["primary"]["by_budget"][mark]
            self.assertEqual(sum(r["attempted"] for r in data["scores"].values()), 3200)
