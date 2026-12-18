"""Gate the optional CUDA experiment with portable synthetic checks."""

from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from benchmarks.training import rev2_modal
from benchmarks.training.rev2_torch_probe import compare


class GraphDecisionTests(unittest.TestCase):
    def test_setup_not_conflated_with_step_speed(self):
        row = dict(seed=1, size="book", params=982214, steps=977, positions=500_000, init="i",
                   update_s=10., fit_s=13., initial_losses=[[2., .5]] * 3,
                   dev=dict(ce=1., hits=3200))
        parity = dict(mean_logit=0., max_logit=0., mean_value=0., max_value=0., changed=1, decisions=8192)
        alt = dict(row, update_s=5., elapsed_s=15., fp32=parity)
        self.assertEqual(compare(row, alt)["update_speedup"], 2.)
        self.assertTrue(compare(row, alt)["candidate"])
        for key, bad in (("seed", 3), ("steps", 1000), ("init", "changed"), ("update_s", -1.)):
            with self.assertRaises(ValueError):
                compare(row, dict(alt, **{key: bad}))
        for key, bad in (("update_s", 9.9), ("dev", dict(ce=1.1, hits=3200)),
                         ("initial_losses", [[1.95, .5]] * 3), ("fp32", dict(parity, changed=9))):
            self.assertFalse(compare(row, dict(alt, **{key: bad}))["candidate"])

    def test_separate_runtime(self):
        m = Mock()
        rev2_modal.make_app(m, None, Mock(), probe_gpu="B200", torch_graph=True)
        kwargs = m.App.return_value.function.call_args.kwargs
        self.assertEqual((kwargs["cpu"], kwargs["max_containers"]), ((2., 2.), 1))
        with self.assertRaises(ValueError):
            rev2_modal.make_app(m, None, Mock(), probe_gpu="B200", cuda_share=True, torch_graph=True)


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "optional Torch dependencies")
class TrainingTests(unittest.TestCase):
    def test_both_sizes_tail_reset_and_export(self):
        import mlx.core as mx
        import torch
        from safetensors.torch import load_file, save_file
        from benchmarks.models.rev2 import build
        from benchmarks.models.rev2_torch import Echo
        from benchmarks.training.rev2_torch_optimizer import Optimizer
        from benchmarks.training.rev2_torch_steps import as_tensors, run

        random = np.random.default_rng(66)
        n, m = 11, 9
        legal = np.arange(m) < random.integers(3, m, (n, 1))
        policy = legal / legal.sum(1, keepdims=True)
        values = random.random(n)
        batch = [random.integers(0, 13, (n, 64)), random.integers(0, 8, (n, 2)),
                 random.integers(0, 64, (n, m, 2)), legal, policy, values]
        data = as_tensors(batch, "cpu")
        order = torch.arange(n)
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "weights.safetensors"
        for size in ("blunder", "book"):
            with mx.stream(mx.cpu):
                m = build(size, "echo")
                m.save_weights(str(path))
            initial = load_file(path)
            model = Echo(size=size)
            opt = Optimizer(model, steps=977)
            results = []
            for _ in range(2):
                opt.reset()
                model.load_state_dict(initial, strict=True)
                report = Mock()
                losses = run(model, opt, data, order, 3, report)
                report.assert_called_once()
                self.assertEqual((int(opt.step_number), losses.shape), (4, (4, 2)))
                results.append(losses)
            np.testing.assert_allclose(*results)
            self.assertTrue(any(not torch.equal(w, initial[k]) for k, w in model.named_parameters()))
            save_file(model.state_dict(), str(path))
            with mx.stream(mx.cpu):
                m.load_weights(str(path), strict=True)
                logits, value = m(*(mx.array(x.numpy()) for x in data[:4]))[:2]
            fp32 = Echo(size=size, precision="fp32")
            fp32.load_state_dict(model.state_dict())
            pred = fp32(*data[:4])[:2]
            for expected, actual in zip((logits, value), pred, strict=True):
                np.testing.assert_allclose(np.asarray(expected), actual.detach().numpy(), atol=.002, rtol=.002)
