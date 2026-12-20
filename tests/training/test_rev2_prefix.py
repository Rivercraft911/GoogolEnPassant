"""Interrupt and extend fitted schedules, using short batches at every boundary."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import chess
import mlx.core as mx
import numpy as np

from benchmarks.training import rev2, rev2_prefix
from gep.board import encode_boards
from gep.training.core import digest, save_json


class PrefixTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rng = np.random.default_rng(113)
        manifest = []
        for i in range(9):
            boards = []
            for _ in range(5):
                board = chess.Board()
                for _ in range(2):
                    board.push(rng.choice(list(board.legal_moves)))
                boards.append(board)
            x, aux, _ = encode_boards(boards)
            m = np.zeros((5, 80, 2), np.uint8)
            for j, board in enumerate(boards):
                m[j, :2] = [(mv.from_square, mv.to_square) for mv in list(board.legal_moves)[:2]]
            score = np.full((5, 80), -1., np.float32)
            score[:, 0] = rng.uniform(.1, .9, size=5)
            teacher = np.zeros_like(score)
            teacher[:, 1] = 1.
            path = self.root / f"part{i}.npz"
            np.savez(path, x=x.astype(np.uint8), aux=aux.astype(np.uint8), m=m, count=np.full(5, 2, np.uint8),
                     score=score, teacher=teacher)
            manifest.append(dict(file=path.name, rows=5, sha256=digest(path)))
        self.manifest = self.root / "manifest.json"
        save_json(self.manifest, dict(shards=manifest[:-1], dev=manifest[-1]["sha256"]))
        self.opts = dict(manifest=self.manifest, dev=path, size="book", variant="echo", seed=24,
                         blend=.8, batch=2, warmup=1, share_plateau=True)
        self.short = self.root / "short"
        self.long = self.root / "long"

    def test_resume_longer_and_finish_decay(self):
        boundary = {}
        def observe(stage, trainer, panel):
            if trainer.step_number == 9:
                scores, value, _ = trainer.model(*panel[:4])
                boundary[stage] = [np.asarray(t.astype(mx.float32)).copy() for t in (scores, value)]
        short = rev2.fit(**self.opts, out=self.short, positions=20, on_state=observe)
        self.assertEqual(short["prefix_blocks"], 3)
        self.assertEqual(short["curve"][2]["prefix_state_sha256"], digest(self.short/"prefix.safetensors"))
        def stop():
            if (self.long / "progress.json").exists():
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            rev2.fit(**self.opts, out=self.long, positions=40, share_from=self.short, check=stop,
                     on_state=observe)
        self.assertEqual(set(boundary), {"saving", "loaded"})
        for a, b in zip(boundary["saving"], boundary["loaded"], strict=True):
            np.testing.assert_array_equal(a, b)
        extended = rev2.fit(**self.opts, out=self.long, positions=40, share_from=self.short)
        direct = rev2.fit(**self.opts, out=self.root/"control", positions=40)
        self.assertEqual(extended["share_from"]["positions"], 15)
        self.assertEqual(extended["share_from"]["steps"], 9)
        self.assertEqual(extended["curve"][:3], short["curve"][:3])
        self.assertEqual(extended["dev"], direct["dev"])
        for a, b in zip(extended["curve"], direct["curve"], strict=True):
            for key in ("positions", "step", "order", "mean_batch_loss", "tensors_sha256", "random_key"):
                self.assertEqual(a[key], b[key], key)
        self.assertNotEqual(extended["curve"][3]["tensors_sha256"], short["curve"][3]["tensors_sha256"])
        self.assertEqual(extended, rev2.fit(**self.opts, out=self.long, positions=40, share_from=self.short))

    def test_smaller_player_uses_its_own_optimizer_and_book_visit_order(self):
        from benchmarks.training import v64_blunder as small
        from benchmarks.evaluation.v64_endpoints import Fit

        opts = dict(self.opts, size="blunder")
        saved = self.root/"smaller"
        longer = self.root/"smaller-long"
        boundary = {}

        def observe(stage, trainer, panel):
            if trainer.step_number == 9:
                scores, value, _ = trainer.model(*panel[:4])
                boundary[stage] = [np.asarray(v.astype(mx.float32)).copy() for v in (scores, value)]

        book = rev2.fit(**self.opts, out=self.short, positions=20)
        first = rev2.fit(**opts, out=saved, positions=20, on_state=observe)
        self.assertEqual(small.matched(book, first, None), [])
        self.assertEqual(first["params"], 469142)
        parent = Fit(saved/"model.safetensors", first, dict(metadata=digest(saved/"model.json")))
        reference = rev2.fit(**self.opts, out=self.long, positions=40, share_from=self.short)

        def interrupt():
            if (longer/"progress.json").exists():
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            rev2.fit(**opts, out=longer, positions=40, share_from=saved, on_state=observe, check=interrupt)
        self.assertEqual(set(boundary), {"saving", "loaded"})
        for a, b in zip(boundary["saving"], boundary["loaded"], strict=True):
            np.testing.assert_array_equal(a, b)
        row = rev2.fit(**opts, out=longer, positions=40, share_from=saved)
        self.assertEqual(small.matched(reference, row, parent), first["curve"][:3])
        direct = rev2.fit(**opts, out=self.root/"small-control", positions=40)
        self.assertEqual([r["tensors_sha256"] for r in row["curve"]],
                         [r["tensors_sha256"] for r in direct["curve"]])
        for bad in (dict(share_from=reference["share_from"]), dict(passes=3), dict(blend=.5),
                    dict(arm="custom"), dict(curve=row["curve"][:-1]),
                    dict(curve=row["curve"][:-1]+[dict(row["curve"][-1], order="changed")])):
            with self.assertRaises(ValueError):
                small.matched(reference, {**row, **bad}, parent)
        with self.assertRaises(ValueError):
            small.folders(self.root, 180)

    def test_copy_early_state_to_independent_cooldown_folder(self):
        from benchmarks.training.v64_cooldown import initialize, project
        def done():
            if (self.long / "progress.json").exists():
                if len(rev2.read(self.long / "progress.json")["curve"]) == 3:
                    raise InterruptedError
        with self.assertRaises(InterruptedError):
            rev2.fit(**self.opts, out=self.long, positions=40, check=done)
        doc = rev2.read(self.long / "progress.json")
        boundary = project(doc, 20)
        expected = digest(self.long/doc["state"])
        initialize(self.long/doc["state"], self.short, boundary)
        resumed = rev2.fit(**self.opts, out=self.short, positions=20)
        direct = rev2.fit(**self.opts, out=self.root/"control", positions=20)
        for a, b in zip(resumed["curve"], direct["curve"], strict=True):
            self.assertEqual(a["tensors_sha256"], b["tensors_sha256"])
        self.assertEqual(resumed["dev"], direct["dev"])
        self.assertEqual(digest(self.long/doc["state"]), expected)
        self.assertEqual(rev2.read(self.long/"progress.json"), doc)
        initialize(self.long/doc["state"], self.short, boundary)
        with self.assertRaises(ValueError):
            project(doc, 21)
        with self.assertRaises(ValueError):
            project(doc, 40)

    def test_bad_recipe_corrupt_or_mismatched_source(self):
        rev2.fit(**self.opts, out=self.short, positions=20)
        def extend(**kw):
            return rev2.fit(**{**self.opts, **kw}, out=self.long, positions=40, share_from=self.short)
        for kw in (dict(blend=.7), dict(seed=42), dict(order_seed=11), dict(warmup=2)):
            with self.assertRaisesRegex(ValueError, "Source fit"):
                extend(**kw)
        path = self.short / "prefix.safetensors"
        with path.open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Invalid pre-decay"):
            extend()

    def test_no_forks_into_a_changed_objective_or_midblock(self):
        with self.assertRaisesRegex(ValueError, "fixed-label"):
            rev2.fit(**self.opts, out=self.short, positions=20, method="fade")
        with self.assertRaisesRegex(ValueError, "inside a block"):
            rev2.fit(**self.opts, out=self.short, positions=10)
        with self.assertRaisesRegex(ValueError, "Invalid schedule"):
            rev2_prefix.check_rates(24, 12, 1)
