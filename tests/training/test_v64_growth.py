from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import chess
import mlx.core as mx
import numpy as np

from benchmarks.training import rev2, v64_growth as growth
from gep.board import encode_boards
from gep.training.core import digest, save_json


class GrowthTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.enterContext(redirect_stdout(StringIO()))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.plan = self.root/"training.json"
        boards = [chess.Board() for _ in range(3)]
        for b, line in zip(boards[1:], ("e2e4 e7e5", "d2d4 d7d5"), strict=True):
            for uci in line.split():
                b.push_uci(uci)
        x, a, _ = encode_boards(boards)
        moves = np.zeros((3, 80, 2), np.uint8)
        for i, b in enumerate(boards):
            moves[i, :2] = [(m.from_square, m.to_square) for m in list(b.legal_moves)[:2]]
        teacher = np.zeros((3, 80), np.float32)
        teacher[:, 1] = 1.
        rows = []
        for i in range(24):
            score = np.full((3, 80), -1, np.float32)
            score[:, 0] = .2 + .01*i
            p = self.root/f"shard-{i}.npz"
            np.savez(p, x=x.astype(np.uint8), aux=a.astype(np.uint8), m=moves,
                     count=np.full(3, 2, np.uint8), teacher=teacher, score=score)
            rows.append(dict(file=p.name, sha256=digest(p), rows=3))
        save_json(self.plan, dict(shards=rows[:-1], dev=rows[-1]["sha256"]))
        self.short, self.long = [growth.setup(12, n, 2, 1, 3, self.plan) for n in growth.GOALS]
        net = growth.build(self.short, 1)
        self.assertEqual(net.model.passes, 1)
        self.short["init"] = self.long["init"] = rev2.fingerprint(net.params["weights"])
        self.early = self.root/"early"

    def test_separate_phases_and_both_restarts(self):
        def noop():
            pass
        def pause(folder):
            def stop():
                if (folder/"progress.json").exists():
                    raise InterruptedError
            return stop
        with self.assertRaises(InterruptedError):
            growth.phase(self.plan, self.early, self.short, passes=1, stop=pause(self.early))
        growth.phase(self.plan, self.early, self.short, passes=1, stop=noop)
        progress = rev2.read(self.early/"progress.json")
        self.assertEqual(len(progress["curve"]), 12)
        self.assertEqual(progress["curve"][-1]["step"], 24)
        for name, spec in (("matched", self.short), ("extra", self.long)):
            dest = self.root/name
            with self.assertRaises(InterruptedError):
                growth.phase(self.plan, dest, spec, passes=2, early=self.early, stop=pause(dest))
            growth.phase(self.plan, dest, spec, passes=2, early=self.early, stop=noop)
            check = rev2.read(dest/"model.json")
            self.assertEqual(check["curve"][:12], progress["curve"])
            self.assertEqual(check["curve"][-1]["positions"], spec["positions"])
            self.assertEqual(check["curve"][-1]["step"], spec["steps"])
            self.assertEqual(check["passes"], 2)
            self.assertTrue(all(r["passes"] == 2 for r in check["curve"][12:]))
            self.assertEqual(rev2.load_model(dest/"model.safetensors").passes, 2)
        self.assertEqual(rev2.read(self.early/"progress.json"), progress)
        first = rev2.read(self.root/"matched/model.json")["curve"]
        second = rev2.read(self.root/"extra/model.json")["curve"]
        # Same CPU updates through the first decay transition, then independent cooldowns.
        self.assertEqual(first[14]["tensors_sha256"], second[14]["tensors_sha256"])
        self.assertNotEqual(first[15]["tensors_sha256"], second[15]["tensors_sha256"])

        from benchmarks.reporting.v64_growth import checked_player
        donor = rev2.read(self.root/"extra/model.json")
        for name, spec in (("matched", self.short), ("extra", self.long)):
            self.assertEqual(checked_player(self.root, name, spec, progress, donor).row["steps"], spec["steps"])
        mismatch = dict(donor, curve=second[:-1]+[dict(second[-1], order="changed")])
        with self.assertRaises(ValueError):
            checked_player(self.root, "extra", self.long, progress, mismatch)
        with self.assertRaises(ValueError):
            checked_player(self.root, "matched", self.long, progress, donor)

    def test_changed_recipe_or_stage(self):
        with self.assertRaises(ValueError):
            growth.setup(12, 8, 2, 1, 3, self.plan)
        fake = dict(spec=self.short, curve=[dict(positions=36)]*12)
        growth.compatible(fake, self.long)
        for field in ("seed", "one_pass_positions", "warmup", "init"):
            with self.assertRaises(ValueError):
                growth.compatible(fake, {**self.long, field: 17})
        with self.assertRaises(ValueError):
            growth.phase(self.plan, self.early, self.short, passes=2, stop=lambda: None)

    def test_three_pass_models_match_orders_and_restart_at_real_step(self):
        from benchmarks.reporting import v64_depth as report
        from benchmarks.training import v64_depth as depth

        folder = self.root/"control"
        folder.mkdir()
        control = rev2.fit(self.plan, self.root/"shard-23.npz", folder, size="book", variant="echo",
                           seed=12, positions=60, blend=.8, batch=2, warmup=1, share_plateau=True)
        source = rev2.read(folder/"progress.json")["spec"]
        self.assertEqual(source["prefix_blocks"], 15)
        initial = digest(folder/"prefix.safetensors")
        for arm in depth.ARMS:
            spec = depth.schedule(source, arm)
            out = self.root/arm
            def pause():
                if (out/"progress.json").exists():
                    raise InterruptedError
            with self.assertRaises(InterruptedError):
                depth.fit(self.plan, out, spec, folder, control["curve"], pause)
            cursor = rev2.read(out/"progress.json")
            self.assertEqual(cursor["curve"][-1]["step"], 32 if arm == "late" else 2)
            depth.fit(self.plan, out, spec, folder, control["curve"], lambda: None)
            model = report.player(out, spec, control["curve"])
            self.assertEqual(rev2.load_model(model.weights).passes, 3)
            price = report.cost(model.row)
            self.assertEqual(price["new_visits"], 15 if arm == "late" else 60)
            self.assertEqual(price["training_passes"], 135 if arm == "late" else 180)
            wrong = model.row["curve"][:]
            wrong[0] = dict(wrong[0], passes=1)
            with self.assertRaisesRegex(ValueError, "depth"):
                depth.check_curve(spec, wrong, control["curve"])
        self.assertEqual(digest(folder/"prefix.safetensors"), initial)
        with self.assertRaises(ValueError):
            depth.schedule(dict(source, prefix_blocks=14), "late")

    def test_policy_alternatives_share_identical_prefix_and_validate_on_export(self):
        from functools import partial
        from benchmarks.training import v64_depth as depth, v64_focus as focus
        from benchmarks.reporting import v64_depth as report

        folder = self.root/"control"
        folder.mkdir()
        original = rev2.fit(self.plan, self.root/"shard-23.npz", folder, size="book", variant="echo",
                            seed=12, positions=60, blend=.8, batch=2, warmup=1, share_plateau=True)
        source = rev2.read(folder/"progress.json")["spec"]
        runs = {}
        for name in focus.ARMS:
            out = self.root/name
            spec = focus.schedule(source, name)
            depth.train(self.plan, out, spec, folder, original["curve"], lambda: None, 15,
                        focus.validate, policy=partial(focus.edit, name))
            result = report.player(out, spec, original["curve"], validate=focus.validate)
            runs[name] = result.row["curve"]
            self.assertEqual(runs[name][14]["tensors_sha256"], original["curve"][14]["tensors_sha256"])
            self.assertEqual([r["adjustment"]["arm"] for r in runs[name][15:]], [name]*5)
            self.assertEqual(rev2.load_model(result.weights).passes, 2)
        focus.matched(runs, 15)

    def test_replaying_positions_preserves_visit_permutations_and_restart(self):
        from benchmarks.training import v64_replay as replay
        from benchmarks.reporting.v64_depth import player

        source = self.root/"fresh"
        state = self.root/"shared.safetensors"

        def keep(stage, net, _):
            if stage == "saving" and net.step_number == 8:
                net.save(state)

        original = rev2.fit(self.plan, self.root/"shard-23.npz", source, size="book", variant="echo",
                            seed=12, positions=36, blend=.8, batch=2, warmup=1, share_plateau=True, on_state=keep)
        base = rev2.read(source/"progress.json")["spec"]
        spec = replay.schedule(base)
        self.assertEqual(spec["shards"], 3*base["shards"][:4])
        self.assertEqual(spec["fresh_positions"], 12)
        out = self.root/"replay"
        before = digest(state)

        def pause():
            if (out/"progress.json").exists():
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            replay.fit(self.plan, out, spec, original["curve"], state, pause)
        self.assertEqual(len(rev2.read(out/"progress.json")["curve"]), 5)
        for target in (out, self.root/"continuous"):
            replay.fit(self.plan, target, spec, original["curve"], state, lambda: None)
        checked = player(out, spec, original["curve"], validate=replay.validate).row
        self.assertEqual(digest(state), before)
        self.assertEqual(checked["steps"], 24)
        self.assertEqual(checked["curve"][3]["tensors_sha256"], original["curve"][3]["tensors_sha256"])
        self.assertNotEqual(checked["curve"][4]["tensors_sha256"], original["curve"][4]["tensors_sha256"])
        other = rev2.read(self.root/"continuous/model.json")
        self.assertEqual([r["tensors_sha256"] for r in checked["curve"]],
                         [r["tensors_sha256"] for r in other["curve"]])
        bad = dict(spec, shards=base["shards"])
        with self.assertRaises(ValueError):
            replay.validate(bad, checked["curve"], original["curve"])
        with self.assertRaises(ValueError):
            replay.schedule(dict(base, shards=spec["shards"]))
