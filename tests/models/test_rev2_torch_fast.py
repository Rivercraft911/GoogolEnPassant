"""Synthetic CPU checks for optional CUDA benchmark operators. No updates."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch


HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch.nn import functional as F
    from benchmarks.models import rev2_torch as echo
    from benchmarks.models.rev2_torch_fast import MODES, implementation
    from tests.models.test_rev2_torch import inputs, tensors


@unittest.skipUnless(HAS_TORCH, "optional torch dependency")
class FastEchoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(torch.device("cpu"))
        cls.enterClassContext(torch.random.fork_rng(devices=[]))
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    @staticmethod
    def model(size, precision):
        torch.random.default_generator.manual_seed(7162)
        model = echo.Echo(size, precision)
        for block in model.blocks:
            # Nonzero residuals keep all four board biases on the loss path.
            torch.nn.init.normal_(block.proj.weight, std=.04)
            torch.nn.init.normal_(block.down.weight, std=.04)
        return model

    def evaluate(self, model):
        x, a, moves, legal, policy, target = tensors(inputs())
        masks = []

        def keep_bias(module, args, bias):
            bias.retain_grad()
            masks.append(bias)

        with model.blocks[0].gab.register_forward_hook(keep_bias):
            out = model(x, a, moves, legal, with_hidden=True)
        logits, value = out[:2]
        loss = (logits.logsumexp(-1) - (policy * logits).sum(-1)).mean()
        loss = loss + .5 * F.binary_cross_entropy_with_logits(value, target)
        loss.backward()
        self.assertEqual(len(masks), 2)
        for mask in masks:
            self.assertIsNotNone(mask.grad)
            self.assertTrue(torch.isfinite(mask.grad).all() and mask.grad.abs().max() > 0)
        self.assertTrue((logits[~legal] == -1e9).all())
        grads = {}
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertEqual(p.grad.dtype, torch.float32)
            grads[name] = p.grad.detach()
        return tuple(t.detach() for t in out), loss.detach(), grads

    def parity(self, mode):
        for size in ("blunder", "book"):
            for precision in ("bf16", "fp32"):
                with self.subTest(size=size, precision=precision):
                    original = self.model(size, precision)
                    ref, loss, expected = self.evaluate(original)
                    with implementation(mode):
                        model = echo.Echo(size, precision)
                        model.load_state_dict(original.state_dict(), strict=True)
                        out, actual, grads = self.evaluate(model)
                    self.assertEqual(expected.keys(), grads.keys())
                    if precision == "fp32":
                        torch.testing.assert_close((out, actual, grads), (ref, loss, expected), atol=0, rtol=0)
                        continue
                    torch.testing.assert_close(out, ref, atol=.04, rtol=0)
                    torch.testing.assert_close(actual, loss, atol=.003, rtol=0)
                    self.assertTrue(torch.equal(out[0].argmax(-1), ref[0].argmax(-1)))
                    for keys in (expected, ["templates.weight"]):
                        g = torch.cat([expected[k].flatten() for k in keys])
                        h = torch.cat([grads[k].flatten() for k in keys])
                        self.assertLess(float((g - h).norm() / g.norm()), .08)

    def test_native(self):
        self.parity("native")

    def test_sdpa(self):
        self.parity("sdpa")

    def test_bad_mode_or_unsupported_attention_is_visible_and_restored(self):
        original = echo._Block.forward, echo._GAB.gelu, echo._norm
        self.assertEqual(MODES, ("reference", "native", "sdpa"))
        with self.assertRaisesRegex(ValueError, "Unknown Echo"), implementation("missing"):
            self.fail("Unexpected fallback")
        model = self.model("blunder", "bf16")
        with patch.object(F, "scaled_dot_product_attention", side_effect=RuntimeError("unsupported mask")):
            with self.assertRaisesRegex(RuntimeError, "unsupported mask"), implementation("sdpa"):
                model(*tensors(inputs(batch=1))[:4])
        self.assertEqual((echo._Block.forward, echo._GAB.gelu, echo._norm), original)

    def test_nested_contexts_preserve_independent_bank(self):
        model = self.model("blunder", "bf16")
        x = tensors(inputs(batch=1))[:4]
        bank, calls = echo._GAB.forward, []

        def override(gab, *args):
            calls.append((echo._GAB.gelu, echo._norm))
            return bank(gab, *args)

        original = echo._GAB.gelu, echo._norm
        with torch.no_grad(), patch.object(echo._GAB, "forward", override):
            for mode in ("native", "sdpa"):
                with implementation(mode):
                    self.assertIs(echo._GAB.forward, override)
                    active = echo._GAB.gelu, echo._norm
                    self.assertNotEqual(active, original)
                    model(*x)
                    with implementation("reference"):
                        model(*x)
                    model(*x)
                    self.assertEqual(calls, [active] * 8 + [original] * 8 + [active] * 8)
                    calls.clear()
                self.assertIs(echo._GAB.forward, override)
                self.assertEqual((echo._GAB.gelu, echo._norm), original)
