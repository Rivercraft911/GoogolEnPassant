from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.training import rev2_short as short


class ShortTest(unittest.TestCase):
    def test_same_short_schedule_and_separate_roots(self):
        root = Path("/experiment/v63/short/pin")
        for size in short.SIZES:
            plan = short.schedule(size)
            self.assertEqual(plan, dict(size=size, seed=6231, order_seed=6231, positions=1_000_000,
                                        batch=512, warmup=256))
            self.assertEqual(short.budget.steps(plan), 1954)
        self.assertEqual(short.folder(root, "holyhell"), Path("/experiment/v63/release-budget/pin/holy-candidate"))
        self.assertEqual(short.folder(root, "book"), root / "book")
        with self.assertRaises(ValueError):
            short.schedule("other")

    def test_verify_rejects_a_long_schedule_and_a_different_shuffle(self):
        for edit in ("none", "shuffle", "steps", "teacher"):
            with self.subTest(edit=edit), TemporaryDirectory() as tmp:
                path = Path(tmp)
                orders, shards = ["a", "b"], ["block1", "block2"]
                w, p = path / "model.safetensors", path / "predictions.npz"
                w.write_bytes(b"weights")
                p.write_bytes(b"predictions")
                short.save(path / "request.json", dict(contract="pin", recipe=short.RECIPE, archive=short.gate.MANIFEST,
                    device="metal", schedule=short.schedule("book"), orders=orders, initial=dict(common="init"),
                    teacher="different" if edit == "teacher" else short.gate.L1))
                meta = dict(size="book", seed=6231, positions=1_000_000, steps=19540 if edit == "steps" else 1954,
                            batch=512, warmup=256, optimizer="muon", precision="bf16", passes=2, variant="echo",
                            blend=.8, params=982214, shards=shards, weights_sha256=short.digest(w),
                            predictions_sha256=short.digest(p), init="init",
                            curve=[dict(order=k) for k in (orders[::-1] if edit == "shuffle" else orders)])
                short.save(path / "model.json", meta)
                short.save(path / "receipt.json", dict(request=short.digest(path/"request.json"),
                           model=short.digest(path/"model.json"), weights=short.digest(w), predictions=short.digest(p)))
                if edit == "none":
                    self.assertEqual(short.verify(path, "book", "pin", shards, orders), meta)
                    w.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    short.verify(path, "book", "pin", shards, orders)
