"""Synthetic CPU checks for graph input reuse over multiple Echo shards."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np


HAS_TORCH = find_spec("torch") and find_spec("safetensors")
if HAS_TORCH:
    import torch
    from safetensors.torch import load_file, save_file
    from benchmarks.training import rev2_torch_steps as steps, rev2_torch_train as trainer


def arrays(seed, n=11, width=7):
    rng = np.random.default_rng(seed)
    legal = np.arange(width) < rng.integers(2, width + 1, (n, 1))
    policy = legal / legal.sum(1, keepdims=True)
    return [rng.integers(13, size=(n, 64), dtype=np.int32), rng.integers(8, size=(n, 2), dtype=np.int32),
            rng.integers(64, size=(n, width, 2), dtype=np.int32), legal, policy.astype(np.float32),
            rng.random(n, dtype=np.float32)]


@unittest.skipUnless(HAS_TORCH, "Optional Torch and safetensors dependencies")
class MultiShardTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(torch.device("cpu"))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(632)

    def test_continuous_schedule_matches_eager_with_two_short_tails(self):
        self.assertEqual((trainer.ROWS, trainer.BATCH, trainer.WARMUP), (500_000, 512, 256))
        self.enterContext(patch.multiple(trainer, ROWS=11, BATCH=3))
        seed, method = 605, "native+expanded"
        model = trainer.Echo()
        save_file(model.state_dict(), str(self.root / "init-blunder.safetensors"))
        dev = arrays(65, n=4)
        np.savez(self.root / "dev-input.npz", *dev)

        # Independent eager loop with fresh tensors and one continuous optimizer.
        opt = trainer.Optimizer(model, 8, warmup=256)
        expected = []
        with trainer.methods(method):
            for i in range(2):
                source = arrays(i)
                np.savez(self.root / f"train-{i:02d}.npz", *source)
                data = steps.as_tensors(source, "cpu")
                order = np.random.default_rng([seed, i]).permutation(11).astype(np.int32)
                batches = torch.from_numpy(order).long().split(3)
                losses = torch.stack([steps.update(model, opt, data, ids) for ids in batches])
                expected.append((sha256(order.tobytes()).hexdigest(), losses.mean(0).tolist()))

        # Like a captured graph, retain the first shard's original tensors.
        retained = []
        sizes = []

        def simulate(m, local, data, order, batch, check, *, replay):
            self.assertIsNone(replay)
            self.assertTrue(all(p.grad is None for p in m.parameters()))
            if not retained:
                retained.extend(data)
            for before, current in zip(retained, data, strict=True):
                self.assertEqual(before.data_ptr(), current.data_ptr())

            def full(ids):
                sizes.append(len(ids))
                return steps.update(m, local.opt, retained, ids)

            return steps.run(m, local, data, order, batch, check, replay=full)

        guard = Mock()
        with patch.object(trainer, "run", simulate):
            report = trainer.train(self.root, "blunder", seed, method, 2, guard, device="cpu")
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["finite"])
        self.assertEqual((report["steps"], report["positions"], report["tail"]), (8, 22, 2))
        self.assertEqual(report["method"], method)
        self.assertEqual(report["params"], 469142)
        self.assertEqual(sizes, [3] * 6)
        self.assertTrue(guard.called)
        self.assertEqual(report["update_s"], sum(r["train_s"] for r in report["curve"]))
        self.assertLessEqual(report["update_s"], report["elapsed_s"])
        for i, (row, (digest, mean)) in enumerate(zip(report["curve"], expected, strict=True), 1):
            self.assertEqual((row["step"], row["positions"], row["order"]), (4*i, 11*i, digest))
            np.testing.assert_array_equal(row["mean_batch_loss"], mean)
        final = load_file(self.root / "torch-blunder.safetensors")
        torch.testing.assert_close(final, model.state_dict(), rtol=0., atol=0.)
        reference = trainer.Echo(precision="fp32").eval()
        reference.load_state_dict(final, strict=True)
        with torch.no_grad(), np.load(self.root / "torch-blunder.npz") as predictions:
            logits, value = reference(*steps.as_tensors(dev, "cpu")[:4])[:2]
            np.testing.assert_array_equal(predictions["logits"], logits.numpy())
            np.testing.assert_array_equal(predictions["value"], value.numpy())

    def test_changed_shapes_rejected_before_copy(self):
        path = self.root / "shard.npz"
        np.savez(path, *arrays(91))
        data = trainer._load(path, "cpu", rows=11)
        original = [x.clone() for x in data]
        for bad in (arrays(92, width=8), arrays(93, n=10), arrays(94)[:-1]):
            np.savez(path, *bad)
            with self.assertRaises(ValueError):
                trainer._load(path, "cpu", rows=11, buffers=data)
            torch.testing.assert_close(data, original, rtol=0., atol=0.)

    def test_invalid_plan_and_interruption_before_loading(self):
        for count in (0, -1, True):
            with self.assertRaises(ValueError):
                trainer.train(self.root, "book", 91, "reference+baseline", count, Mock(), device="cpu")
        with self.assertRaises(TimeoutError):
            trainer.train(self.root, "book", 91, "reference+baseline", 2,
                          Mock(side_effect=TimeoutError), device="cpu")
