from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from benchmarks.reporting import v65, v65_games as games, v65_panels as panels


class Protocol(TestCase):
    def test_count_only_new_games(self):
        self.assertEqual(v65.stage_counts(), dict(extra=1920, original=384, realistic=768,
                                                  balanced=768, chaotic=768, stockfish=1280))
        self.assertEqual(sum(v65.stage_counts().values()), 5888)
        self.assertEqual(games.PROTOCOL["bootstrap_replicates"], 20000)
        self.assertEqual(games.PROTOCOL["cap"], 320)

    def test_reject_duplicate_player_or_wrong_budget(self):
        def fit(m, w, seed=6411):
            return SimpleNamespace(millions=m, row={"weights_sha256": w}, seed=seed)
        control = fit(60, "a")
        self.assertEqual(games.pair({180: fit(180, "b"), 60: control}), (60, 180))
        for other in (fit(180, "a"), fit(120, "b"), fit(180, "b", 6111)):
            with self.assertRaises(ValueError):
                games.pair({60: control, 180: other})

    def test_pair_cap_bounds_before_bootstrap(self):
        early = np.array([[[0., .5], [.5, .5]]])
        late = np.array([[[.5, .5], [.25, .75]]])
        pair = games.paired_change(late, early, ["family", "family"])
        self.assertEqual(pair["bounds"], [-.125, .375])
        self.assertEqual(pair["paired_bootstrap_95pct"], pair["bounds"])

    def test_forecasts_stay_on_the_original_panel_and_bound_caps(self):
        prior = games.reference("refit-60m")
        actual = prior["observed"]["60"]
        outcomes = games.laws()["games"]
        control = outcomes["scores"]["60"]
        observed = deepcopy(control)
        # Replace one draw with an unresolved game.
        low, high = observed["pawn"]["observed_score_bounds"]
        observed["pawn"]["observed_score_bounds"] = [low-.5/192, high+.5/192]
        original = dict(starts=96, families=50, openings=outcomes["openings"], control=control, scores=observed)
        grades = dict(fits={"60": actual, "180": {"weights": "new"}},
                      losses={"60": actual, "180": {"kl": actual["kl"]}})
        result = panels.forecasts(grades, original)
        self.assertAlmostEqual(result["errors"]["policy"]["flat"]["absolute"], 0., delta=1e-12)
        np.testing.assert_allclose(result["errors"]["matches"]["l1"]["flat"]["signed_pp"], 0., atol=1e-12)
        bounds = result["errors"]["matches"]["pawn"]["flat"]["absolute_pp"]
        self.assertEqual(bounds[0], 0.)
        self.assertAlmostEqual(bounds[1], 50/192)
        for field, value in (("starts", 320), ("families", 96), ("openings", "wrong")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                panels.forecasts(grades, dict(original, **{field: value}))

    def test_account_for_both_gains_and_losses_on_teacher_misses(self):
        l1 = np.arange(10000) < 8085
        pawn = (np.arange(10000) >= 980) & (np.arange(10000) < 8439)
        before = np.zeros_like(l1)
        after = np.zeros_like(before)
        before[8100:8110] = True
        after[8108:8120] = True
        rows = [dict(Moves="a b " * ((i % 5) + 1)) for i in range(10000)]
        result = panels.recovery(before, after, l1, pawn, rows)
        misses = result["groups"]["missed"]
        self.assertEqual((misses["n"], misses["retained"], misses["lost"], misses["gained"]), (1915, 2, 8, 10))
        self.assertEqual(result["solver_turns"]["four_plus"]["n"], 4000)
        rows[0]["Moves"] = "a"
        with self.assertRaises(ValueError):
            panels.recovery(before, after, l1, pawn, rows)

    def test_stop_before_checking_a_student(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            (work / "v65").mkdir()
            (work / "v65/STOP").touch()
            with self.assertRaises(SystemExit):
                v65.run(work, execute=True)
            self.assertFalse((work / "v65/evaluation").exists())


@skipUnless(os.getenv("V65_HISTORY"), "Requires V64 games and panels on the SSD")
class HistoricalReplay(TestCase):
    """Use the known 60M vs 30M score to exercise the same reader before the long fit ends."""

    @classmethod
    def setUpClass(cls):
        cls.work = Path(os.environ["V65_HISTORY"]).resolve()
        cls.control = v65.book.parent(cls.work)
        cls.suites = games.suites(cls.work, cls.control)
        cls.fits = {30: games.dev.finished(cls.work, cls.work / "v64/scale/book-6411-30m"), 60: cls.control}

    def test_preflight(self):
        with mx.stream(mx.cpu):
            self.assertEqual(v65.preflight(self.work, self.control, self.suites), v65.stage_counts())

    def test_historical_games_including_direct(self):
        reference = games.reference("extra-60m")["games"]
        suite = replace(self.suites["extra"], scores=reference["scores"]["30"])
        with TemporaryDirectory() as temp, patch.object(games.dev, "play", side_effect=AssertionError):
            root = Path(temp)
            out = root / "extra"
            out.mkdir()
            for name in ("book-30m", "pawn", "l1"):
                path = f"60m-vs-{name}"
                (out / path).symlink_to(suite.control / path, target_is_directory=True)
            result = games.compare(self.work, root, self.fits, suite, lambda: None, execute=False)
        self.assertEqual(result["scores"]["direct"], reference["direct"]["60m-30m"])
        self.assertEqual(result["changes"], reference["changes"]["60m-30m"])
        for opponent in games.OPPONENTS:
            self.assertEqual(result["scores"][opponent], reference["scores"]["60"][opponent])

    def test_historical_engine_with_caps(self):
        prior = games.reference("stockfish-60m")
        with TemporaryDirectory() as temp, mx.stream(mx.cpu), patch.object(games.arena, "stockfish",
                                                                           side_effect=AssertionError):
            root = Path(temp)
            out = root / "stockfish"
            out.mkdir()
            for nodes in games.engine.BUDGETS:
                path = f"60-vs-{nodes}"
                (out / path).symlink_to(self.work / "v64/engine-eval/6411" / path, target_is_directory=True)
            result = games.stockfish(self.work, root, self.fits, self.suites["extra"], lambda: None, execute=False)
        self.assertEqual(result["attempted"], 1280)
        for nodes, row in result["results"].items():
            self.assertEqual(row["scores"]["60"], prior["results"][nodes]["scores"]["60"])
            self.assertEqual(row["change"], prior["results"][nodes]["changes"]["60-30"])

    def test_historical_full_lines_and_loss(self):
        with mx.stream(mx.cpu), TemporaryDirectory() as temp:
            sample, values = games.dev.losses(self.work, Path(temp), self.fits, lambda: None)
            protocol = panels.v64_panels.cpu_protocol()
            archive, teacher, pawn = panels.anchors(self.work, protocol, self.control)
        source = games.laws()
        self.assertEqual(sample, source["frozen"]["panel"])
        receipts = panels.v64_errors.receipts(self.work / "v64/scale-eval/panels")
        outcome = []
        for mark in (30, 60):
            self.assertTrue(values[mark].items() <= source["fits"][str(mark)].items())
            outcome.append(panels.v64_errors.flags(receipts, protocol, archive["fits"][str(mark)]))
        puzzles = panels.read_puzzles(self.work / panels.cases.PUBLIC)
        groups = panels.recovery(*outcome, teacher, pawn, puzzles)["groups"]
        known = games.reference("recovery")["outcomes"]["puzzles"]["changes"]["60m-30m"]
        for key, old in (("all", "all"), ("solved", "l1_solved"), ("missed", "l1_missed")):
            self.assertEqual(groups[key], known[old])
