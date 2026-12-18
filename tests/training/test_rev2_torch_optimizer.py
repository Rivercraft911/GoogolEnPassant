"""CPU checks of the optional Torch update against the MLX release optimizer."""

from importlib.util import find_spec
import unittest

import numpy as np

if find_spec("torch"):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    from benchmarks.training.rev2_torch_optimizer import Optimizer


def tiny():
    # Include repeated tall, wide and square matrices, a singleton, and
    # non-Muon matrices whose shapes match the Muon batches.
    shapes = [(4, 8), (8, 4), (4, 4), (4, 8), (8, 4), (4, 4), (5, 7), (4, 8)]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(63)
        model = torch.nn.Module()
        model.blocks = torch.nn.ModuleList(torch.nn.Linear(c, r) for r, c in shapes)
        model.templates = torch.nn.Linear(8, 4)
        model.head = torch.nn.Linear(4, 8)
        return model


@unittest.skipUnless(find_spec("torch"), "Optional Torch dependency")
class OptimizerTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("mlx"), "MLX reference required")
    def test_release_schedule_weights_and_state(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_unflatten

        self.enterContext(mx.stream(mx.cpu))
        from gep.training.scale_core import make_optimizer

        rng = np.random.default_rng(881)
        model = tiny()
        params = dict(model.named_parameters())
        for steps, warmup in [(17, 3), (9, 256)]:
            opt = Optimizer(model, steps, warmup)
            ref = make_optimizer("muon", steps, warmup)
            weights = tree_unflatten([(k, mx.array(p.detach().numpy())) for k, p in params.items()])
            ref.init(weights)
            for i in range(steps + 1):
                with self.subTest(steps=steps, i=i):
                    for k, p in params.items():
                        g = torch.from_numpy(rng.normal(size=p.shape).astype(np.float32))
                        if k.startswith(("blocks.", "templates.")):
                            g = g.bfloat16().float()
                        p.grad = g
                    # A joint norm or missing epsilon breaks this group.
                    model.blocks[0].weight.grad.mul_(1e4)
                    model.blocks[3].weight.grad.mul_(1e-5)
                    model.blocks[7].weight.grad.zero_()
                    model.head.bias.grad.mul_(1e-8)
                    grads = tree_unflatten([(k, mx.array(p.grad.numpy())) for k, p in params.items()])
                    weights = ref.apply_gradients(grads, weights)
                    mx.eval(weights, ref.state)
                    opt.step()
                    self.assertEqual(opt.step_number.item(), i + 1)
                    for j, group in enumerate(ref.optimizers):
                        self.assertEqual(opt.rates[j].item(), group.learning_rate.item())
                        self.assertEqual(opt.step_number.item(), group.step.item())
                        for name, expected in tree_flatten(group.state):
                            if name in ("step", "learning_rate"):
                                continue
                            path, key = name.rsplit(".", 1)
                            np.testing.assert_array_equal(opt.state[path][key].numpy(), np.asarray(expected),
                                                          err_msg=name)
                    for k, expected in tree_flatten(weights):
                        actual = params[k].detach().numpy()
                        # The two BLAS backends round batched Muon products differently.
                        tol = 5e-7 if "m" not in opt.state[k] and i else 0.
                        np.testing.assert_allclose(actual, np.asarray(expected), atol=tol, rtol=0., err_msg=k)

    def test_graph_reset_preserves_storage_and_gradients(self):
        model = tiny()
        opt = Optimizer(model, 8)
        loss = sum((p.bfloat16() if k.startswith(("blocks.", "templates.")) else p).square().sum()
                   for k, p in model.named_parameters())
        loss.backward()
        grads = [p.grad.clone() for p in model.parameters()]

        def buffers():
            return [opt.step_number, opt.rates, *(t for s in opt.state.values() for t in s.values())]

        def pointers():
            return [t.data_ptr() for t in buffers()]

        original = pointers()
        calls = []

        class Trace(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                calls.append(func)
                return func(*args, **(kwargs or {}))

        with Trace():
            opt.step()
        self.assertIn(torch.ops.aten._foreach_mul.Tensor, calls)
        self.assertNotIn(torch.ops.aten._local_scalar_dense.default, calls)
        opt.step()
        self.assertEqual(pointers(), original)
        updated = [p.detach().clone() for p in model.parameters()]
        opt.reset()
        self.assertEqual(pointers(), original)
        self.assertTrue(all(torch.count_nonzero(t) == 0 for t in buffers()))
        for p, w, g in zip(model.parameters(), updated, grads):
            self.assertTrue(torch.equal(p, w))
            self.assertTrue(torch.equal(p.grad, g))

    def test_invalid_schedule_precision_and_missing_grad(self):
        model = tiny()
        for steps, warmup in [(3, 1), (4, 0)]:
            with self.assertRaises(ValueError):
                Optimizer(model, steps, warmup)
        opt = Optimizer(model, 4)
        with self.assertRaisesRegex(ValueError, "Missing gradient"):
            opt.step()
        self.assertEqual(opt.step_number.item(), 0)
        with self.assertRaisesRegex(ValueError, "FP32"):
            Optimizer(model.bfloat16(), 4)
