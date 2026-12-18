from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import numpy as np

from benchmarks.training.rev2 import (
    alter_policy, cached_inputs, fit, load_inputs, load_model, read, select, teacher_share,
)
from benchmarks.training import rev2_regret as regret
from benchmarks.data import rev2_labels as labels
from benchmarks.reporting.rev2_comparison import check_match
from gep.board import encode_boards
from gep.training.core import digest, save_json


class Rev2Trial(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.enterContext(redirect_stdout(StringIO()))
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        board = chess.Board()
        rows = []
        for move in list(board.legal_moves):
            state = board.copy()
            state.push(move)
            rows.append(state)
        entries = []
        for i in range(3):
            path = self.tmp / f"boards{i}.npz"
            x, aux, _ = encode_boards(rows[5*i:5*i+5])
            m = np.zeros((5, 80, 2), np.uint8)
            m[:, :2] = [[12, 28], [11, 27]]
            score = np.full((5, 80), -1., np.float32)
            score[:, 0] = .5
            teacher = np.zeros_like(score)
            teacher[:, 1] = 1.
            np.savez(path, x=x.astype(np.uint8), aux=aux.astype(np.uint8), m=m, count=np.full(5, 2, np.uint8),
                     score=score, teacher=teacher)
            entries.append(dict(file=path.name, rows=5, sha256=digest(path)))
        self.dev = path
        self.manifest = self.tmp / "manifest.json"
        save_json(self.manifest, dict(shards=entries[:2], dev=entries[-1]["sha256"]))
        self.opts = dict(dev=self.dev, manifest=self.manifest, out=self.tmp / "fit",
                         size="blunder", variant="feedback", seed=6101, positions=9,
                         blend=.8, batch=2, warmup=1)

    def test_short_batches_reload_and_resume(self):
        def stop():
            if (self.tmp / "fit/progress.json").exists():
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            fit(**self.opts, check=stop)
        with self.assertRaisesRegex(ValueError, "resume"):
            fit(**{**self.opts, "seed": 6102})
        record = fit(**self.opts)
        self.assertEqual(record["steps"], 5)
        self.assertEqual([s["positions"] for s in record["curve"]], [5, 9])
        self.assertEqual(record, fit(**self.opts))
        path = self.tmp / "fit/model.safetensors"
        self.assertTrue(load_model(path).passes == 2)
        with self.assertRaisesRegex(ValueError, "specification"):
            fit(**{**self.opts, "variant": "echo"})
        with self.assertRaisesRegex(ValueError, "specification"):
            fit(**self.opts, method="permute")
        save_json(path.with_suffix(".json"), {**record, "passes": 3})
        with self.assertRaisesRegex(ValueError, "metadata"):
            load_model(path)
        path.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "changed"):
            load_model(path)

    def test_regret_masks_support_per_board_and_shuffles_only_observations(self):
        raw = np.array([[.1, -1., .95, .45], [-1., .5, -1., -1.], [.8, .8, -1., -1.]], np.float32)
        labels = regret.targets(raw, shuffle=False, seed=7)
        np.testing.assert_allclose(labels, [[.85, -1, 0., .5], [-1]*4, [0, 0, -1, -1]])
        shuffled = regret.targets(raw, shuffle=True, seed=7)
        np.testing.assert_array_equal(shuffled >= 0, labels >= 0)
        np.testing.assert_array_equal(np.sort(shuffled), np.sort(labels))
        self.assertFalse(np.array_equal(labels, shuffled))
        legal = mx.ones(raw.shape, dtype=mx.bool_)
        grad = mx.grad(regret.masked_loss)(mx.zeros(raw.shape), mx.array(labels), legal)
        expected = np.where(labels >= 0, (.5 - labels) / np.array([[6], [2], [4]]), 0.)
        np.testing.assert_allclose(grad, expected, atol=1e-6)
        self.assertEqual(regret.masked_loss(mx.zeros(raw.shape), mx.array(labels), ~legal).item(), 0)

    def test_regret_is_present_only_in_the_optimizer_and_resume_state(self):
        spec = read(self.manifest)
        for item in spec["shards"]:
            path = self.tmp / item["file"]
            with np.load(path) as z:
                arrays = dict(z)
            arrays["score"][:, 1] = [.4, .9, .1, .7, .7]
            np.savez(path, **arrays)
            item["sha256"] = digest(path)
        save_json(self.manifest, spec)
        opts = dict(self.opts, variant="echo", snapshots=[5])
        def stop():
            if (opts["out"] / "progress.json").exists():
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            fit(**opts, auxiliary="regret", check=stop)
        with self.assertRaisesRegex(ValueError, "resume"):
            fit(**opts, auxiliary="regret_shuffled")
        result = fit(**opts, auxiliary="regret")
        state = mx.load(str(opts["out"] / "state-1.safetensors"))
        self.assertIn("weights.training_regret.weight", state)
        self.assertTrue(any(k.startswith("optimizer.") and "training_regret" in k for k in state))
        self.assertGreater(mx.abs(state["weights.training_regret.weight"]).max().item(), 0.)
        self.assertEqual((result["params"], result["training_params"]), (469142, 469175))
        for folder in [opts["out"], opts["out"] / "at-5"]:
            model = load_model(folder / "model.safetensors")
            self.assertNotIn("training_regret", model.parameters())
        again = fit(**dict(opts, out=self.tmp / "clean"), auxiliary="regret")
        self.assertEqual(again["dev"], result["dev"])
        plain = fit(**dict(opts, out=self.tmp / "plain"))
        self.assertEqual(result["init"], plain["init"])
        self.assertNotEqual(result["dev"], plain["dev"])
        with self.assertRaisesRegex(ValueError, "specification"):
            fit(**opts)

    def test_preordered_batches_and_cache_keep_the_exact_cpu_result(self):
        cached_inputs.cache_clear()
        self.addCleanup(cached_inputs.cache_clear)
        original = fit(**self.opts)
        options = dict(self.opts, out=self.tmp / "fast", sync_every=32, preorder=True, cache_inputs=True)
        fit(**options)
        first = read(options["out"] / "model.json")
        self.assertEqual(first["batching"], {"sync_every": 32, "preorder": True})
        self.assertEqual(first["steps"], 5)
        self.assertEqual(first["dev"], original["dev"])
        for a, b in zip(first["curve"], original["curve"], strict=True):
            self.assertEqual(a["order"], b["order"])
            np.testing.assert_array_equal(a["mean_batch_loss"], b["mean_batch_loss"])
        a, b = [mx.load(str(p / "model.safetensors")) for p in (self.opts["out"], options["out"])]
        self.assertEqual(set(a), set(b))
        self.assertTrue(mx.stack([mx.array_equal(a[k], b[k]) for k in a]).all().item())
        self.assertEqual(cached_inputs.cache_info().misses, 2)
        fit(**dict(options, out=self.tmp / "more", seed=6209))
        self.assertEqual(cached_inputs.cache_info().hits, 2)
        with self.assertRaisesRegex(ValueError, "specification"):
            fit(**dict(self.opts, out=options["out"]))
        (self.tmp / "boards0.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            fit(**dict(options, out=self.tmp / "invalid"))

    def test_separate_teacher_labels_keep_base_order_but_change_the_cache_key(self):
        class Teacher:
            sha = next(iter(labels.EXPORTS))
            def __call__(self, x, aux, moves, legal):
                return np.where(legal, .5, 0.).astype(np.float32)
        self.addCleanup(cached_inputs.cache_clear)
        cached_inputs.cache_clear()
        base = read(self.manifest)["shards"]
        rows = [labels.label(Teacher(), self.tmp / s["file"], s, self.tmp / f"bt4-{i:02d}.npz",
                             batch=3, check=lambda: None) for i, s in enumerate(base)]
        path = self.tmp / "teacher.json"
        spec = labels.publish(path, Teacher.sha, rows, base)
        meta, files = labels.bind(path, base, spec["labels_sha256"])
        self.assertEqual(meta, spec)
        trained = fit(**self.opts, cache_inputs=True, label_manifest=path)
        control = fit(**dict(self.opts, out=self.tmp / "l1"), cache_inputs=True)
        check_match(trained, control)
        self.assertEqual(cached_inputs.cache_info().misses, 4)
        self.assertNotEqual(trained["dev"], control["dev"])
        self.assertEqual(trained["teacher_export"], Teacher.sha)
        self.assertEqual(trained["labels_sha256"], digest(path))
        with self.assertRaisesRegex(ValueError, "specification"):
            fit(**self.opts)
        with self.assertRaisesRegex(ValueError, "manifest"):
            labels.bind(path, base, "0"*64)
        with self.assertRaisesRegex(ValueError, "order"):
            labels.bind(path, list(reversed(base)))
        with self.assertRaisesRegex(ValueError, "different source"):
            labels.unpack((*files[0][:2], "wrong", Teacher.sha), np.ones((5, 2), bool))
        files[0][0].write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Changed teacher"):
            fit(**self.opts, label_manifest=path, cache_inputs=True)

    def test_v27_shuffle_is_separate_from_initialization(self):
        import hashlib
        opts = dict(self.opts, order_seed=27000)
        custom = fit(**opts)
        plain = fit(**dict(self.opts, out=self.tmp / "other"))
        self.assertEqual(custom["init"], plain["init"])
        self.assertEqual(custom["order_seed"], 27000)
        self.assertNotIn("order_seed", plain)
        for i, n in enumerate((5, 4)):
            expected = np.random.default_rng([27000, i]).permutation(n).astype(np.int32)
            self.assertEqual(custom["curve"][i]["order"], hashlib.sha256(expected.tobytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, "specification"):
            fit(**self.opts)
        with self.assertRaisesRegex(ValueError, "specification"):
            fit(**dict(opts, out=self.tmp / "other"))

    def test_teacher_withdrawal(self):
        shares = [teacher_share(.8, "fade", i, 1, 10) for i in range(10)]
        np.testing.assert_allclose(shares, [.8] * 5 + [.64, .32, 0, 0, 0])
        self.assertEqual(teacher_share(.8, "raw", 9, 1, 10), .8)
        with self.assertRaises(ValueError):
            teacher_share(0., "fade", 0, 5, 10)
        result = fit(**self.opts, method="fade")
        self.assertEqual([r["teacher_share"] for r in result["curve"]], [.8, 0.])
        self.assertEqual(fit(**self.opts, method="fade"), result)
        with self.assertRaises(ValueError):
            fit(**self.opts)

    def test_mix_and_shards(self):
        self.assertEqual(select(self.manifest, 6)[0][1]["rows"], 1)
        with self.assertRaises(ValueError):
            select(self.manifest, 11)
        data = load_inputs(self.dev, 3, .8)
        np.testing.assert_allclose(np.asarray(data[4])[:, :2], [[.2, .8]] * 3)
        np.testing.assert_array_equal(np.asarray(data[5]), [.5] * 3)
        with np.load(self.dev) as raw:
            corrupted = dict(raw)
        corrupted["teacher"][0, 2] = .01
        np.savez(self.dev, **corrupted)
        with self.assertRaisesRegex(ValueError, "teacher"):
            load_inputs(self.dev, 3, .8)
        with self.assertRaisesRegex(ValueError, "changed"):
            fit(**self.opts)

    def test_revisit_reproduces_continuation_when_the_rows_are_equal(self):
        from benchmarks.training import rev2_revisit as revisit

        parent, seed = self.tmp / "fit", 6211
        root = self.tmp / "diagnostic"
        (self.tmp / "v61/data").mkdir(parents=True)
        (self.tmp / "v59/panel").mkdir(parents=True)
        (self.tmp / "v59/panel/dev.npz").hardlink_to(self.dev)
        spec = dict(candidate=revisit.BLEND)
        # The two synthetic sources have identical training arrays and different row metadata.
        # The regular trainer sees different files. The fork explicitly reads the first twice.
        with np.load(self.tmp / "boards0.npz") as data:
            np.savez(self.tmp / "boards1.npz", **data, source_line=np.arange(5))
        (self.tmp / "v61/data/boards0.npz").hardlink_to(self.tmp / "boards0.npz")
        source = read(self.manifest)
        source["shards"][1]["sha256"] = digest(self.tmp / "boards1.npz")
        save_json(self.manifest, source)
        shards, dev = select(self.manifest, 10)
        opts = dict(self.opts, seed=seed, positions=10, variant="echo", snapshots=[5])
        schedule = dict(revisit.gate.SCHEDULE, positions=10, steps=6, batch=2, warmup=1)
        self.enterContext(patch.multiple(revisit.gate, SCHEDULE=schedule, SNAPSHOTS=[5]))
        self.enterContext(patch.multiple(revisit, HALF=1, TOTAL=2, BLOCK=5, STEP=3))
        self.enterContext(patch.object(revisit, "settings", return_value=(parent, shards, dev)))

        def stop():
            if (parent / "progress.json").exists():
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            fit(**opts, check=stop)
        revisit.capture(self.tmp, root, spec, seed)
        record = fit(**opts)
        untouched = digest(parent / "model.json")
        revisit.fit(self.tmp, root, spec, seed, lambda: None)
        fork = root / str(seed)
        other = read(fork / "repeat/model.json")
        a, b = (load_model(f / "model.safetensors") for f in (parent, fork / "repeat"))
        self.assertEqual(revisit.fingerprint(a.parameters()), revisit.fingerprint(b.parameters()))
        self.assertEqual(other["dev"], record["dev"])
        self.assertEqual(other["shards"], shards[:1] * 2)
        self.assertEqual(other["unique_rows"], 5)
        self.assertEqual(digest(parent / "model.json"), untouched)
        revisit.fit(self.tmp, root, spec, seed, lambda: None)
        (fork / "midpoint.safetensors").write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            revisit.fit(self.tmp, root, spec, seed, lambda: None)

    def test_intermediate_snapshot_has_its_own_cursor_and_digest(self):
        with self.assertRaisesRegex(ValueError, "boundaries"):
            fit(**self.opts, snapshots=[4])
        record = fit(**self.opts, snapshots=[5])
        folder = self.opts["out"] / "at-5"
        marker = read(folder / "model.json")
        self.assertEqual((marker["steps"], marker["positions"]), (3, 5))
        self.assertEqual((marker["schedule_steps"], marker["schedule_positions"]), (5, 9))
        self.assertEqual(record["curve"][0]["dev"], marker["dev"])
        model = folder / "model.safetensors"
        self.assertEqual(load_model(model).passes, 2)
        with self.assertRaisesRegex(ValueError, "specification"):
            fit(**self.opts)
        model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            fit(**self.opts, snapshots=[5])

    def test_redistribute_and_permute(self):
        soft = np.array([[.2, .3, .1, .4, 0], [.5, .15, .25, .1, 0]], np.float32)
        legal = soft > 0
        known = np.array([[0, 1, 0, 1, 0], [1, 0, 0, 0, 0]], bool)
        archive = np.array([[0, .9, 0, .1, 0], [1, 0, 0, 0, 0]], np.float32)
        result = alter_policy(soft, known, legal, archive, "redistribute", 12)
        np.testing.assert_allclose(result[0], [.2, .63, .1, .07, 0], atol=1e-7)
        np.testing.assert_array_equal(result[1], soft[1])
        def shuffled():
            return alter_policy(soft, known, legal, archive, "permute", 15)
        control = shuffled()
        self.assertFalse(np.array_equal(control, soft))
        np.testing.assert_array_equal(control, shuffled())
        np.testing.assert_array_equal(control[known | ~legal], soft[known | ~legal])
        np.testing.assert_array_equal(np.sort(control, axis=1), np.sort(soft, axis=1))
        with self.assertRaises(ValueError):
            load_inputs(self.dev, 1, 0., "permute")
