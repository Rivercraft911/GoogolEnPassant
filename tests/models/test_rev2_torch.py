"""Optional CPU checks for the PyTorch Echo port. No optimizer steps."""

from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np


HAS_TORCH = find_spec("torch") is not None
HAS_MLX = find_spec("mlx") is not None
if HAS_TORCH:
    import torch
    from torch.nn import functional as F
    from benchmarks.models.rev2_torch import Echo


def inputs(batch=3, moves=80):
    rng = np.random.default_rng(3301)
    pieces = rng.integers(0, 13, size=(batch, 64), dtype=np.int32)
    pieces[rng.random((batch, 64)) < .5] = 0
    aux = np.column_stack([rng.integers(0, 16, size=batch), rng.integers(0, 9, size=batch)]).astype(np.int32)
    pairs = rng.integers(0, 64, size=(batch, moves, 2), dtype=np.int32)
    legal = np.arange(moves) < rng.integers(7, moves + 1, size=(batch, 1))
    pairs[~legal] = -1
    targets = (rng.random((batch, moves)) * legal).astype(np.float32)
    targets /= targets.sum(-1, keepdims=True)
    value = rng.random(batch).astype(np.float32)
    return pieces, aux, pairs, legal, targets, value


def tensors(data):
    return tuple(torch.from_numpy(x).long() if x.dtype == np.int32 else torch.from_numpy(x) for x in data)


@unittest.skipUnless(HAS_TORCH, "optional torch dependency")
class EchoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(torch.device("cpu"))
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_sizes_and_padding(self):
        for bad in (("other", "bf16"), ("book", "fp16")):
            with self.assertRaises(ValueError):
                Echo(*bad)
        x, a, m, legal = tensors(inputs(moves=18))[:4]
        legal[0] = False
        for size, count in (("blunder", 469142), ("book", 982214)):
            model = Echo(size)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            self.assertEqual(set(model.state_dict()), set(dict(model.named_parameters())))
            self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
            with torch.no_grad():
                out = model(x, a, m, legal, with_hidden=True)
                other = model(x, a, m.masked_fill(~legal[..., None], 255), legal, with_hidden=True)
                torch.testing.assert_close(out, other, atol=0, rtol=0)
                self.assertTrue((out[0][~legal] == -1e9).all())
                self.assertTrue(all(torch.isfinite(v).all() for v in out))
                self.assertEqual([tuple(t.shape) for t in out], [(3, 18), (3,), (3, 18, 2, 64), (3, 18, 32)])
                with self.assertRaises(ValueError):
                    model(x, a, m, legal, refine=False, with_hidden=True)

    def test_static_export(self):
        model = Echo()
        sample = tensors(inputs(batch=1, moves=11))[:4]
        graph = torch.export.export(model, sample, strict=True)
        for node in graph.graph.nodes:
            self.assertNotIn(str(node.target), ("aten._local_scalar_dense.default", "aten.nonzero.default"))
        torch.testing.assert_close(graph.module()(*sample), model(*sample))


@unittest.skipUnless(HAS_TORCH and HAS_MLX, "optional torch and mlx comparison")
class ParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx
        cls.enterClassContext(mx.stream(mx.cpu))
        cls.enterClassContext(torch.device("cpu"))
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    @staticmethod
    def flat(tree):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        return {key: np.array(v.astype(mx.float32)) for key, v in tree_flatten(tree)}

    def models(self, size, precision, *, active=True):
        import mlx.core as mx
        from benchmarks.models.rev2 import build
        from gep.training.scale_core import compute_weights
        mx.random.seed(425007)
        reference = build(size, "echo")
        if active:
            # Fresh models have zero residual projections. Exercise the entire backbone.
            for block in reference.blocks:
                for layer in (block.proj, block.down):
                    layer.weight = mx.random.normal(layer.weight.shape) * .04
        weights = self.flat(reference.parameters())
        model = Echo(size, precision)
        model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()}, strict=True)
        reference.update(compute_weights(reference.parameters(), precision))
        return reference, model

    def test_geometry(self):
        from gep.models.backbone import BETWEEN, RAYS, REL
        model = Echo()
        for array, buffer in [(BETWEEN, model.between), (RAYS, model.rays), (REL, model.relative)]:
            np.testing.assert_array_equal(np.asarray(array), buffer.numpy())

    @unittest.skipUnless(find_spec("safetensors"), "optional safetensors dependency")
    def test_strict_checkpoint_round_trip(self):
        from safetensors.torch import load_file, save_file
        with tempfile.TemporaryDirectory() as tmp:
            for size in ("blunder", "book"):
                original, model = self.models(size, "fp32")
                path = str(Path(tmp) / "mlx.safetensors")
                original.save_weights(path)
                model.load_state_dict(load_file(path), strict=True)
                exported = str(Path(tmp) / "torch.safetensors")
                save_file(model.state_dict(), exported)
                restored, _ = self.models(size, "fp32", active=False)
                restored.load_weights(exported, strict=True)
                before = self.flat(original.parameters())
                for key, value in self.flat(restored.parameters()).items():
                    np.testing.assert_array_equal(value, before[key])

    def test_bf16_nonlinearities_and_backward(self):
        import mlx.core as mx
        import mlx.nn as nn
        from benchmarks.models.rev2_torch import _Softmax, _silu
        grid = np.arange(-64, 64, dtype=np.float32).reshape(4, 32) / 16
        x = torch.from_numpy(grid).bfloat16().requires_grad_()
        z = mx.array(grid).astype(mx.bfloat16)
        g = np.cos(grid).astype(np.float32)
        for f, h in ((_silu, nn.silu), (_Softmax.apply, lambda u: mx.softmax(u, axis=-1, precise=True))):
            y = f(x)
            grad, = torch.autograd.grad(y, x, torch.from_numpy(g).bfloat16())
            ref, back = h(z), mx.grad(lambda u: (h(u) * mx.array(g).astype(mx.bfloat16)).sum())(z)
            for a, b in ((y, ref), (grad, back)):
                np.testing.assert_array_equal(a.detach().float().numpy(), np.asarray(b.astype(mx.float32)))

    def compare(self, size, precision, active):
        import mlx.core as mx
        import mlx.nn as nn
        from gep.training.scale_core import policy_terms
        ref, model = self.models(size, precision, active=active)
        batch = inputs()
        args = tuple(map(mx.array, batch))
        x, a, moves, legal, policy, target = tensors(batch)
        expected = ref(*args[:4], with_hidden=True)
        output = model(x, a, moves, legal, with_hidden=True)
        np.testing.assert_array_equal(np.asarray(expected[0]).argmax(-1), output[0].argmax(-1).numpy())
        bf = precision == "bf16" and active
        for left, right in zip(expected, output, strict=True):
            diff = np.abs(np.asarray(left) - right.detach().numpy())
            self.assertLess(float(diff.max()), .04 if bf else 2e-5)
            self.assertLess(float(diff.mean()), .006 if bf else 2e-6)
        with torch.no_grad():
            policy_only = model(x, a, moves, legal, refine=False)[0]
            direct = ref(*args[:4], refine=False)[0]
            np.testing.assert_allclose(policy_only.numpy(), np.asarray(direct), atol=.04 if bf else 2e-5, rtol=0)

        def loss(m):
            logits, value, _ = m(*args[:4])
            return policy_terms(logits, logits, value, args[4], args[5])[0]

        reference_loss, grads = nn.value_and_grad(ref, loss)(ref)
        logits, value = output[:2]
        actual = (logits.logsumexp(-1) - (policy * logits).sum(-1)).mean()
        actual = actual + .5 * F.binary_cross_entropy_with_logits(value, target)
        self.assertLess(abs(float(reference_loss) - actual.item()), .003 if bf else 1e-5)
        actual.backward()
        expected = self.flat(grads)
        tensors_by_name = dict(model.named_parameters())
        self.assertEqual(expected.keys(), tensors_by_name.keys())
        squared_error = squared_norm = 0.
        for k, g in expected.items():
            actual = tensors_by_name[k].grad
            self.assertIsNotNone(actual, k)
            self.assertEqual(actual.dtype, torch.float32)
            h = actual.numpy()
            self.assertTrue(np.isfinite(h).all(), k)
            error = float(np.square(h - g).sum(dtype=np.float64))
            norm = float(np.square(g).sum(dtype=np.float64))
            self.assertLessEqual(error, (.35 if bf else .005)**2 * norm + 1e-14, k)
            squared_error += error
            squared_norm += norm
        tolerance = .08 if bf else .002 if precision == "bf16" else .0001
        self.assertLess((squared_error / squared_norm)**.5, tolerance)

    def test_outputs_and_policy_value_gradients(self):
        for size in ("blunder", "book"):
            for precision, active in (("fp32", True), ("bf16", True), ("bf16", False)):
                with self.subTest(size=size, precision=precision, active=active):
                    self.compare(size, precision, active)
