import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from benchmarks.evaluation import v64_endpoints as ev
from benchmarks.evaluation.rev2_matches import digest, read
from benchmarks.reporting import v64_endpoints as study


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return digest(path)


def fixture(work, mark):
    """Small test receipts with the same 500K boundaries as the actual runs."""
    from benchmarks.data.rev2_scale_cache import TRAIN_DEV

    folder = work / f"book-{mark}"
    folder.mkdir()
    weights = folder / "model.safetensors"
    weights.write_bytes(str(mark).encode())
    root = work / "v63/scale-cache"
    n = mark * 2
    setup = dict(format=1, selection=ev.SELECTION, teacher=ev.L1, dev=TRAIN_DEV, batch=64)
    request = write(root / "request.json", setup)
    shards = [dict(file=f"shard{i:03d}.npz", index=i, request=request, rows=500_000,
                   sha256=str(i), teacher=ev.L1) for i in range(n)]
    sha = write(root / f"manifest{n}.json", dict(**setup, request=request, shards=shards))
    checks = [dict(file=r["file"], rows=r["rows"], checked=256, flips=0, max_error=0.) for r in shards]
    write(root / f"verified{n}-metal.json", dict(manifest=sha, device="metal", checks=checks))
    row = dict(inference="rev2", size="book", variant="echo", seed=6411, init="start",
               params=982214, positions=mark*1_000_000, steps=mark*1954, batch=512, passes=2,
               warmup=256, optimizer="muon", precision="bf16", blend=.8, dev_sha256=TRAIN_DEV,
               weights_sha256=digest(weights),
               shards=[{k: r[k] for k in ("file", "sha256", "rows")} for r in shards],
               curve=[dict(positions=(i+1)*500_000, step=(i+1)*977, order=str(i)) for i in range(n)])
    write(folder / "model.json", row)
    return folder


class FinishedTests(unittest.TestCase):
    def setUp(self):
        mx.set_default_device(mx.cpu)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.folders = {m: fixture(self.work, m) for m in (10, 30, 60)}

    def test_matched_fits(self):
        a, b, c = [ev.finished(self.work, path) for path in self.folders.values()]
        self.assertEqual(list(ev.cohort(c, [b, a])), [10, 30, 60])
        for sequence in ([a, a], [c]):
            with self.assertRaises(ValueError):
                ev.cohort(c, sequence)
        for field, value in (("seed", 6412), ("init", "other"), ("weights_sha256", c.row["weights_sha256"]),
                             ("curve", [dict(order="other")]*20), ("shards", a.row["shards"][::-1])):
            altered = ev.Fit(a.weights, dict(a.row, **{field: value}), a.sources)
            with self.assertRaises(ValueError):
                ev.cohort(c, [altered])

    def test_reject_midrun_or_changed_teacher_and_verification(self):
        folder = self.folders[10]
        path = folder / "model.json"
        row = read(path)
        for change in (dict(schedule_positions=60_000_000), dict(steps=20), dict(teacher_adjustment="fade"),
                       dict(dev_sha256="other"), dict(shards=row["shards"][::-1]), dict(blend=.75),
                       dict(curve=row["curve"][:-1]), dict(auxiliary="regret"), dict(positions=5_000_000)):
            write(path, dict(row, **change))
            with self.assertRaises(ValueError):
                ev.finished(self.work, folder)
        write(path, row)
        receipt = self.work / "v63/scale-cache/verified20-metal.json"
        data = read(receipt)
        data["checks"][0]["flips"] = 1
        write(receipt, data)
        with self.assertRaises(ValueError):
            ev.finished(self.work, folder)

    def test_recheck_completion_and_inherited_history(self):
        folder = self.folders[30]
        parent = ev.finished(self.work, self.folders[10])
        fit = ev.finished(self.work, folder)
        row = dict(fit.row, share_from=dict(model_sha256=parent.sources["metadata"], positions=7_500_000))
        model = write(folder / "model.json", row)
        request = write(folder / "request.json",
                        dict(selection=ev.SELECTION, manifest=fit.sources["manifest"],
                             audit=fit.sources["verification"], seed=6411, positions=30_000_000,
                             parent=parent.sources["metadata"]))
        with self.assertRaises(FileNotFoundError):
            ev.finished(self.work, folder)
        done = dict(model=model, request=request, new_visits=22_500_000)
        write(folder / "completed.json", done)
        current = ev.finished(self.work, folder)
        ev.cohort(current, [parent])
        parent.row["curve"][14]["prefix_state_sha256"] = "changed"
        with self.assertRaises(ValueError):
            ev.cohort(current, [parent])
        write(folder / "completed.json", dict(done, new_visits=30_000_000))
        with self.assertRaises(ValueError):
            ev.finished(self.work, folder)

    def test_direct_and_paired_games(self):
        from benchmarks.evaluation import rev2_league

        fits = {m: ev.finished(self.work, folder) for m, folder in self.folders.items()}
        families = list(range(50)) + list(range(46))
        reference = study.baseline()
        sha = read(study.RESULTS / "v63-endpoint-games.json")["openings"]

        def mock_match(dest, starts, pooled, first, second, labels, stop):
            self.assertEqual(families, labels)
            value = {10: .25, 30: .375, 60: .5}[first.millions]
            if isinstance(second, ev.Fit):
                self.assertEqual(first.millions, 60)
                value = .75
            score = dict(attempted=192, completed=192, incomplete=0, score=value,
                         observed_score_bounds=[value, value])
            return score, np.full((1, len(labels), 2), value)

        with (patch.object(rev2_league, "opening_book", return_value=(Path("dev"), sha, families)) as openings,
              patch.object(study, "check", side_effect=lambda path, stamp: path),
              patch.object(ev, "play") as play, patch.object(ev, "verify", side_effect=mock_match),
              patch("builtins.print")):
            info = study.games(self.work, self.work, fits, reference, lambda: None)
        openings.assert_called_once_with(self.work, "final")
        self.assertEqual(play.call_count, 8)
        self.assertEqual(info["completed"], 8*192)
        self.assertEqual(set(info["direct"]), {"60m-10m", "60m-30m"})
        self.assertEqual(info["direct"]["60m-30m"]["score"], .75)
        self.assertEqual(info["changes"]["60m-10m"]["l1"]["bounds"], [.25, .25])
        self.assertEqual(info["changes"]["60m-30m"]["pawn"]["paired_bootstrap_95pct"], [.125, .125])

    def test_stops_and_loss_only(self):
        for name in ("v64/STOP", "v63/control/STOP"):
            path = self.work / name
            write(path, {})
            with self.assertRaises(SystemExit):
                study.run(self.work, self.folders[10], [])
            path.unlink()
        reference = study.baseline()
        panel = {k: reference[k] for k in ("panel", "boards", "target_entropy")}
        with patch.object(ev, "losses", return_value=(panel, {10: {"kl": .17}})), patch.object(study, "games") as play:
            result = study.run(self.work, self.folders[10], [], loss_only=True)
            play.assert_not_called()
        self.assertIsNone(result["games"])
        self.assertEqual(result["fits"]["10"]["kl"], .17)


class ScoreTests(unittest.TestCase):
    def test_cached_matches_are_verify_only_and_new_games_check_stops(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            with patch.object(ev.matches, "load") as load, patch.object(ev.matches, "_play") as play:
                load.return_value = (lambda _: [], {})
                play.side_effect = lambda first, choose, *args: choose([])
                stops = iter([False, True])
                def stop():
                    if next(stops):
                        raise SystemExit("Stop requested")
                with self.assertRaises(SystemExit):
                    ev.play(None, None, None, dest, stop)
                write(dest / "summary.json", {})
                ev.play(None, None, None, dest, lambda: None)
                self.assertEqual(play.call_count, 1)

    def test_original_predictions_and_unresolved_games(self):
        baseline = study.baseline()
        previous = study.forecasts(baseline, 10, {"kl": .17}, {})
        self.assertEqual(previous["observed_v63"]["kl"]["predicted"], baseline["observed"]["book"]["10"]["kl"])
        for mark in (30, 60):
            games = dict(pawn=dict(observed_score_bounds=[.55, .55], score=.55),
                         l1=dict(observed_score_bounds=[.3, .4], score=None))
            result = study.forecasts(baseline, mark, {"kl": .15}, games)
            self.assertEqual(set(result), {"floor_0", "floor_0.5", "floor_0.75", "continued_trend"})
            self.assertNotIn("kl", result["continued_trend"])
            mid = result["floor_0.5"]
            expected = baseline["scenarios"]["book"][1]["estimates"][str(mark)]
            self.assertAlmostEqual(mid["kl"]["absolute_error_nats"], abs(expected["kl"]-.15))
            self.assertAlmostEqual(mid["pawn"]["absolute_error_pp"], abs(expected["pawn"]-.55)*100)
            self.assertIsNone(mid["l1"]["absolute_error_pp"])
            self.assertEqual(mid["l1"]["absolute_error_bounds_pp"][0], 0.)

    def test_receipts_and_caps(self):
        fit = ev.Fit(Path(), dict(seed=6411, weights_sha256="a"), dict(metadata="b"))
        candidate = dict(seed=6411, weights_sha256="a", metadata_sha256="b")
        row = dict(candidate=candidate, opponent=dict(weights_sha256=ev.L1), cap=320, block_size=32,
                   device="cpu", rules=ev.RULES, summary_sha256="c")
        report = dict(by_run=[row], wins=0, draws=1, losses=0, incomplete=1, games=2, score=None,
                      grouped=dict(families=1), observed_score_bounds=[.25, .75])
        summary = ev.summarize(report, fit, ev.L1, ["a"])
        self.assertEqual((summary["attempted"], summary["completed"]), (2, 1))
        self.assertEqual(summary["observed_score_bounds"], [.25, .75])
        with self.assertRaises(ValueError):
            ev.summarize(report, fit, "other", ["a"])
        with self.assertRaises(ValueError):
            ev.summarize(dict(report, incomplete=0), fit, ev.L1, ["a"])


@unittest.skipUnless(os.getenv("V64_SMOKE_WORK"), "Set V64_SMOKE_WORK to verify old development receipts")
class HistoricalSmokeTest(unittest.TestCase):
    def test_v59_and_saved_matches(self):
        """Use unsealed 10M Book 6371. No new games or optimizer steps."""
        mx.set_default_device(mx.cpu)
        mx.set_cache_limit(550 * 2**20)
        from benchmarks.evaluation.rev2_league import RIVALS, model, opening_book
        from benchmarks.selfplay.trajectory_arena import _starts

        work = Path(os.environ["V64_SMOKE_WORK"]).resolve()
        root = work / "v64/scale-eval/smoke"
        root.mkdir(parents=True, exist_ok=True)
        def stop():
            ev.guard(work)

        stop()
        sources = study.baseline()["sources"]
        old = {k: read(ev.check(study.RESULTS / f"v63-endpoint-{k}.json", sources[k])) for k in ("v59", "games")}
        row, path, meta = model(work / "v63/book-controls/models/echo-6371")
        fit = ev.Fit(path, row, dict(metadata=meta))
        ref, = [r for r in old["v59"]["results"]["book"]["10"] if r["seed"] == fit.seed]
        self.assertEqual(fit.row["weights_sha256"], ref["weights"])
        panel, losses = ev.losses(work, root, {10: fit}, stop)
        for key, value in panel.items():
            self.assertEqual(value, old["v59"][key])
        for key, value in losses[10].items():
            self.assertAlmostEqual(value, ref[key], places=10)
        starts, sha, families = opening_book(work, "final")
        self.assertEqual(sha, old["games"]["openings"])
        for rival in study.RIVALS:
            saved = work / f"v63/league/short-book-final/echo-vs-{rival}/6371"
            score, rows = ev.verify(saved, starts, root / rival, fit, RIVALS[rival][1], families, stop)
            prior = old["games"]["scores"][f"book-vs-{rival}"]["10"]["by_seed"]
            expected, = [r for r in prior if r["seed"] == fit.seed]
            self.assertEqual(score["receipt"], expected["receipt"])
            self.assertEqual(score["completed"], 192)
            self.assertEqual(score["grouped"]["families"], 50)
            np.testing.assert_array_equal(rows.mean((0, 1)), expected["bounds"])
            # Recheck the first live batch in both seats using the same loaders as new games.
            block = read(saved / "block-000000.json")["games"]
            boards = _starts(read(starts)[:32])
            for candidate, weights in ((True, fit.weights), (False, work / RIVALS[rival][0])):
                stop()
                choose, _ = ev.matches.load(weights)
                actual = [m.uci() for m in choose(boards)]
                expected = [g["line"][g["opening_plies"]] for g in block
                            if (g["candidate_white"] == boards[g["opening"]].turn) == candidate]
                self.assertEqual(actual, expected)
