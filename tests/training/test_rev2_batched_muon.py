from contextvars import Context
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from benchmarks.training.rev2_batched_muon import batched_muon
from gep.training import scale_core


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = [nn.Linear(4, 4) for _ in range(3)]
        self.head = nn.Linear(4, 1)

    def __call__(self, x):
        x = x.astype(self.blocks[0].weight.dtype)
        for block in self.blocks:
            x = mx.tanh(block(x))
        return self.head(x.astype(mx.float32))


def loss(model, x):
    value = mx.square(model(x)).mean()
    return value, mx.stack([value])


def trainer(resume=None, precision="fp32"):
    return scale_core.Trainer("synthetic", 97, 8, warmup=2, precision=precision,
                              model_factory=Tiny, loss_fn=loss, resume=resume)


class BatchedMuonTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))

    def compare(self, a, b, *, exact=False):
        x, y = (dict(tree_flatten(tree)) for tree in (a, b))
        self.assertEqual(x.keys(), y.keys())
        for key, v in x.items():
            self.assertEqual(v.dtype, y[key].dtype)
            if exact:
                np.testing.assert_array_equal(np.asarray(v), np.asarray(y[key]), err_msg=key)
            else:
                np.testing.assert_allclose(np.asarray(v), np.asarray(y[key]), atol=2e-6, rtol=1e-5, err_msg=key)

    def test_update_and_velocity_per_matrix(self):
        rng = np.random.default_rng(780)
        stock = scale_core.make_optimizer("muon", 8, 2)
        with batched_muon():
            grouped = scale_core.make_optimizer("muon", 8, 2)
        shapes = [(4, 8), (8, 4), (4, 4), (4, 8), (8, 4), (4, 4), (4, 8), (5, 7)]
        weights = dict(blocks=[dict(w=mx.array(rng.normal(size=s), mx.float32), b=mx.ones(s[0]))
                               for s in shapes], head=mx.ones((4, 4)))
        normal = fast = weights
        for step in range(8):
            grads = tree_map(lambda w: mx.array(rng.normal(size=w.shape), mx.float32), weights)
            # A joint norm would corrupt all three matrices in the first group.
            grads["blocks"][0]["w"] *= 1e4
            grads["blocks"][3]["w"] *= 1e-5
            grads["blocks"][6]["w"] *= 0.
            normal = stock.apply_gradients(grads, normal)
            with patch.object(mx, "vmap", wraps=mx.vmap) as vmap:
                fast = grouped.apply_gradients(grads, fast)
                self.assertEqual(vmap.call_count, 3)
            self.compare(normal, fast)
            self.compare(stock.state, grouped.state, exact=True)
            self.assertEqual(grouped.optimizers[0].step.item(), step + 1)

    def test_compiled_gradients_and_cross_resume(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        standard = trainer()
        with batched_muon():
            grouped = trainer()
        self.compare(standard.params, grouped.params, exact=True)
        for i in range(8):
            x = mx.arange(4 if i % 3 == 2 else 12, dtype=mx.float32).reshape(-1, 4) / (i + 1)
            grad = nn.value_and_grad(standard.model, loss)
            alt = nn.value_and_grad(grouped.model, loss)
            self.compare(grad(standard.model, x), alt(grouped.model, x))
            self.compare(standard.step(x), grouped.step(x))
            self.compare(standard.params, grouped.params)
            self.compare(standard.opt.state, grouped.opt.state)
            if i == 2:
                standard.save(folder / "standard.safetensors")
                grouped.save(folder / "grouped.safetensors")
                plain = trainer(folder / "grouped.safetensors")
                with batched_muon():
                    fast = trainer(folder / "standard.safetensors")
                for source, resumed in ((grouped, plain), (standard, fast)):
                    self.compare(source.params, resumed.params, exact=True)
                    self.compare(source.opt.state, resumed.opt.state, exact=True)
                standard, grouped = plain, fast
        self.assertEqual((standard.step_number, grouped.step_number), (8, 8))

    def test_bf16_blocks_keep_fp32_master_weights_and_velocities(self):
        standard = trainer(precision="bf16")
        with batched_muon():
            grouped = trainer(precision="bf16")
        x = mx.arange(12, dtype=mx.float32).reshape(3, 4)
        for _ in range(3):
            self.compare(standard.step(x), grouped.step(x))
            self.compare(standard.params, grouped.params)
            self.compare(standard.opt.state, grouped.opt.state)
        self.assertEqual(grouped.model.blocks[0].weight.dtype, mx.bfloat16)
        self.assertEqual(grouped.params["weights"]["blocks"][0]["weight"].dtype, mx.float32)
        self.assertEqual(grouped.opt.optimizers[0].state["blocks"][0]["weight"]["v"].dtype, mx.float32)

    def test_scope_nested_exception_and_unrelated_optimizer(self):
        original = scale_core.make_optimizer
        with self.assertRaises(InterruptedError), batched_muon():
            with batched_muon():
                self.assertIsInstance(scale_core.make_optimizer("adamw", 8), optim.AdamW)
                other = Context().run(scale_core.make_optimizer, "muon", 8)
                self.assertNotIn("apply_gradients", vars(other.optimizers[0]))
            active = scale_core.make_optimizer("muon", 8)
            self.assertIn("apply_gradients", vars(active.optimizers[0]))
            self.assertNotIn("apply_gradients", vars(active.optimizers[1]))
            raise InterruptedError
        self.assertIs(scale_core.make_optimizer, original)
        self.assertNotIn("apply_gradients", vars(original("muon", 8).optimizers[0]))
