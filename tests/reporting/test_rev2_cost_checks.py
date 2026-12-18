"""Synthetic timestamps and checkpoint descriptors. Match and model calls are stubs."""
from contextlib import redirect_stdout
from io import StringIO
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_cost_checks as c
from benchmarks.reporting.rev2_comparison import timed_loss


class CostChecks(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.shards = [dict(file=f"shard{i:02d}.npz", rows=500000, sha256=str(i)) for i in range(20)]
        self.data = dict(shards=[dict(s, seconds=3.) for s in self.shards])
        self.out = self.work / "out"
        self.common = ["--work", str(self.work), "--out", str(self.out)]
        self.pair = {arm: self.fit(arm, blend) for arm, blend in (("candidate", .8), ("archive", 0.))}
        self.a, self.b = [x[1] for x in self.pair.values()]

    def fit(self, name, blend, n=20, seed=6211):
        folder = self.work / f"{name}-{seed}"
        folder.mkdir()
        marks = [1_000_000, 5_000_000] if n == 20 else []
        row = dict(size="blunder", variant="echo", params=469142, passes=2, inference="rev2",
                   blend=blend, seed=seed, batch=512, warmup=256, steps=n*977, positions=n*500000,
                   optimizer="muon", precision="bf16", mlx="stub", init=str(seed), dev_sha256="dev",
                   shards=self.shards[:n], snapshots=marks)
        curve = []
        for i in range(1, n+1):
            point = dict(positions=i*500000, step=i*977, train_s=10., order=str(i))
            if i == 1 or i % 2 == 0:
                point["dev"] = dict(ce=5 - i/10 - blend)
            if point["positions"] in marks:
                child = folder / f"at-{point['positions']}"
                child.mkdir()
                path = child / "model.safetensors"
                path.write_bytes(child.name.encode())
                save(child / "model.json", dict(row, positions=point["positions"], steps=point["step"],
                     schedule_positions=row["positions"], schedule_steps=row["steps"], shards=self.shards[:i],
                     dev=point["dev"], weights_sha256=digest(path)))
                point["snapshot_sha256"] = digest(child / "model.json")
            curve.append(point)
        weights = folder / "model.safetensors"
        weights.write_bytes(folder.name.encode())
        (folder / "predictions.npz").write_bytes(b"stub")
        row.update(weights_sha256=digest(weights), curve=curve, dev=curve[-1]["dev"], train_s=n*10.)
        save(folder / "model.json", row)
        return folder, row

    def test_exact_costs_and_interpolation_without_extrapolation(self):
        old = timed_loss(self.a, self.b, self.data)
        report = c.cost(self.a, self.b, self.data, {})
        for key in ("updates", "shared_six", "single"):
            for field, value in old[key].items():
                self.assertAlmostEqual(report[key][field], value)
        self.assertAlmostEqual(report["updates"]["change"], -.8)
        self.assertAlmostEqual(report["shared_six"]["change"], -.7)
        self.assertAlmostEqual(report["single"]["change"], -.2)
        self.assertEqual(report["candidate_curve"][2]["seconds"], 40.)
        for shard in self.data["shards"]:
            shard["seconds"] = 12.
        self.assertIsNone(c.cost(self.a, self.b, self.data, {})["single"])
        self.a["train_s"] = 999.
        with self.assertRaisesRegex(ValueError, "timing"):
            c.cost(self.a, self.b, self.data, {})

    def test_fade_and_external_cache(self):
        self.a.update(teacher_adjustment="fade")
        for i, row in enumerate(self.a["curve"]):
            row["teacher_share"] = .8 if i < 15 else 0.
        report = c.cost(self.a, self.b, self.data, {})
        self.assertEqual((report["teacher_s"], report["used_shards_s"]), (60., 45.))
        path = self.work / "labels.json"
        items = [dict(source_sha256=s["sha256"], seconds=6.) for s in self.shards]
        save(path, dict(export="teacher", shards=items))
        self.a.update(labels_sha256=digest(path), teacher_export="teacher")
        recipe = dict(label_manifest=str(path))
        report = c.cost(self.a, self.b, self.data, recipe)
        self.assertEqual((report["teacher_s"], report["used_shards_s"]), (120., 90.))
        self.assertEqual(report["shared_six"]["charge_s"], 20.)
        path.write_text(json.dumps(dict(export="teacher", shards=items[::-1])))
        with self.assertRaisesRegex(ValueError, "digest"):
            c.cost(self.a, self.b, self.data, recipe)
        self.a["labels_sha256"] = digest(path)
        with self.assertRaisesRegex(ValueError, "shard order"):
            c.cost(self.a, self.b, self.data, recipe)

    def fake_games(self):
        self.enterContext(patch.object(c, "development", return_value=self.work / "stub-book"))

        def match(a, b, book, folder):
            def record(path):
                return dict(weights_sha256=digest(path), metadata_sha256=digest(path.with_suffix(".json")))
            return dict(candidate=record(a), opponent=record(b), observed_score_bounds=[.4, .6])

        def pool(folders, book, out):
            report = dict(games=len(folders)*256, openings_sha256=c.DEVELOPMENT,
                          observed_score_bounds=[.4, .6], paired_bootstrap_95pct=[.3, .7])
            out.mkdir(parents=True)
            save(out / "summary.json", report)
            return report

        self.enterContext(patch.object(c.matches, "aggregate", side_effect=pool))
        return self.enterContext(patch.object(c.matches, "run", side_effect=match))

    def test_locked_snapshots_and_cost_dispatch(self):
        manifest = self.work / "v61/data/manifest20.json"
        manifest.parent.mkdir(parents=True)
        save(manifest, self.data)
        self.enterContext(patch.object(c.gate, "MANIFEST", digest(manifest)))
        contract = self.work / "test-contract.json"
        save(contract, dict(backends={}, candidate={}))
        args = self.common + ["--size", "blunder", "--contract", str(contract), "--seed", "6211",
                              "--contract-sha256", digest(contract)]
        self.enterContext(patch.object(c.diagnostics, "verified", return_value=(None, {6211: self.pair}, [])))
        match = self.fake_games()
        c.main([*args, "--stage", "cost"])
        self.assertEqual(read(self.out / "blunder/cost/6211.json")["rows"][0]["teacher_s"], 60.)
        match.assert_not_called()
        c.main([*args, "--stage", "curves"])
        self.assertEqual([call.args[0].parent.name for call in match.call_args_list], ["at-1000000", "at-5000000"])
        for call in match.call_args_list:
            self.assertEqual(call.args[0].parent.name, call.args[1].parent.name)
            self.assertEqual(call.args[1].parent.parent, self.pair["archive"][0])
        child = self.pair["candidate"][0] / "at-1000000/model.json"
        child.write_text(json.dumps(dict(read(child), schedule_positions=5000000)))
        self.a["curve"][1]["snapshot_sha256"] = digest(child)
        with self.assertRaisesRegex(ValueError, "snapshot"):
            c.snapshots(self.pair, 1)

    def test_leaders_against_pinned_v27(self):
        path = self.work / "v27/runs/echo-2701/model-10000000.safetensors"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"synthetic")
        save(path.with_suffix(".json"), dict(model="echo", seen=10000000, seed=2701, weights_sha256=digest(path)))
        old = self.work / "v27.json"
        save(old, dict(v27=dict(weights=digest(path), positions=10000000, seed=2701)))
        self.enterContext(patch.object(c, "OLD", old))
        arms = self.work / "arms.json"
        save(arms, {name: [str(self.fit(name, blend, n=10, seed=s)[0]) for s in (6351, 6352)]
                    for name, blend in (("echo", .8), ("pure", 1.))})
        match = self.fake_games()
        c.main([*self.common, "--arms", str(arms), "--control", "echo", "--leaders", "pure", "--stage", "v27"])
        self.assertEqual([call.args[1] for call in match.call_args_list], [path, path])
        self.assertEqual(read(self.out / "development/v27/pure-pooled.json")["games"], 512)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest"):
            c.v27(self.work)

    def test_reproducible_paired_latency_and_identity(self):
        class Board:
            legal_moves = ("first", "second")

            def fen(self):
                return "synthetic"

        boards = [Board() for _ in range(6)]
        order = []

        def load(path):
            def choose(batch):
                self.assertEqual(len(batch), 1)
                order.append((path, boards.index(batch[0])))
                return ["first"]
            return choose, {}

        paths = [folder / "model.safetensors" for folder, _ in self.pair.values()]
        dest = self.out.with_suffix(".json")
        ticks = itertools.count(step=1000000)
        with patch.object(c.matches, "load", side_effect=load), patch.object(c.time, "perf_counter_ns", ticks.__next__):
            report = c.latency(dest, boards, paths, lambda: None)
            self.assertEqual(report, c.latency(dest, boards, paths, lambda: None))
            self.assertEqual(report["paired_ms"]["change"], 0.)
            self.assertEqual(report["candidate"]["median_ms"], 1.)
            self.assertEqual(report["reference"]["group_medians_ms"], [1., 1., 1.])
            self.assertEqual(len(order), 48)
            for j in range(12, len(order), 2):
                (a, i), (b, other) = order[j:j+2]
                self.assertEqual(i, other)
                self.assertEqual(a, paths[(i + (j-12)//12) % 2])
                self.assertNotEqual(a, b)
            with self.assertRaisesRegex(ValueError, "latency inputs"):
                c.latency(dest, boards, paths[::-1], lambda: None)

    def test_latency_sample_preserves_source_order_and_counts(self):
        folder = self.work / "v61/data/pairdev"
        folder.mkdir(parents=True)
        save(folder / "games.json", [dict(root=[s]) for s in ("late", "early", "extra")])
        save(folder / "manifest.json", dict(games_sha256=digest(folder / "games.json")))
        book = self.work / "book.json"
        save(book, [["start"]])

        class Board:
            def push_uci(self, item):
                self.item = item
                self.occupied = (1 << (12 if item == "late" else 13)) - 1
                return True

            def outcome(self, claim_draw):
                return None

        with patch.object(c, "STARTS", 1), \
                patch.object(c, "development", return_value=book), patch.object(c.chess, "Board", Board):
            self.assertEqual([b.item for b in c.latency_boards(self.work)], ["start", "early", "late"])
            (folder / "games.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "digest"):
                c.latency_boards(self.work)
