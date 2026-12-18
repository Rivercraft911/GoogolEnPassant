"""Synthetic checks for the scoped Torch relative-position implementations."""

from importlib.util import find_spec
import unittest


HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from benchmarks.models import rev2_torch as echo
    from benchmarks.models.rev2_torch_relative import check_relative, implementation


@unittest.skipUnless(HAS_TORCH, "Optional Torch dependency")
class RelativeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.device("cpu"))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(64)

    def test_dyadic_table_and_visibility_gradients(self):
        self.assertTrue(check_relative("cpu"))

    def test_complete_gab_gradients(self):
        for width, heads, _ in echo.SIZES.values():
            for dtype in (torch.float32, torch.bfloat16):
                gab = echo._GAB(width, heads, dtype)
                bank = torch.nn.Linear(16, 225)
                x = torch.randn(3, 64, width).to(dtype).requires_grad_()
                masks = torch.randint(2, (3, 4, 4096)).to(dtype).requires_grad_()
                relative = torch.from_numpy(echo._geometry()["relative"])
                cot = torch.randn(3, heads, 64, 64).to(dtype)
                inputs = [x, masks, *gab.parameters(), *bank.parameters()]

                def run(name):
                    with implementation(name):
                        out = gab(x, gab.cast(dtype), echo._affine(bank, dtype), relative, masks)
                    return out, torch.autograd.grad(out, inputs, cot)

                expected, grads = run("baseline")
                for name in ("relative", "expanded"):
                    with self.subTest(name=name, width=width, dtype=dtype):
                        out, alt = run(name)
                        self.assertEqual(out.dtype, dtype)
                        torch.testing.assert_close(out, expected, atol=0., rtol=0.)
                        # Moving the gather before the linear layer also moves BF16 rounding.
                        limit = .02 if dtype == torch.bfloat16 else 2e-5
                        for a, b in zip(grads, alt, strict=True):
                            self.assertEqual(a.dtype, b.dtype)
                            error = (a.float() - b.float()).norm()
                            self.assertLessEqual(error, limit * a.float().norm())

    def test_inverse_survives_context_exit_without_checkpoint_changes(self):
        original = echo._GAB.forward
        args = torch.zeros(1, 64, dtype=torch.long), torch.zeros(1, 2, dtype=torch.long)
        with self.assertRaises(InterruptedError), implementation("relative"):
            model = echo.Echo()
            keys = set(model.state_dict())
            with torch.inference_mode():
                model.features(*args)
            model.features(*args).sum().backward()
            raise InterruptedError
        self.assertIs(echo._GAB.forward, original)
        self.assertEqual(set(model.state_dict()), keys)
        inverse = model.blocks[0].gab._relative_inverse
        self.assertTrue(all(b.gab._relative_inverse is inverse for b in model.blocks))
        # Each query sees 64 distinct offsets, so the inverse covers every pair once.
        pairs = inverse.gather(1, model.relative.view(64, 64))
        torch.testing.assert_close(pairs.flatten(), torch.arange(4096, dtype=torch.int16))
        self.assertEqual((inverse >= 0).sum().item(), 4096)
        with self.assertRaises(ValueError), implementation("unknown"):
            pass
