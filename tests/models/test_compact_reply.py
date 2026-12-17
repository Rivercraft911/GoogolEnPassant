import unittest

import mlx.core as mx
from mlx.utils import tree_flatten

from gep.models.compact_reply import CompactReply, CompactReplyControl
from gep.models.backbone import count_params
from gep.training.scale_core import compute_weights


class CompactReplyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(41)
        self.inputs = (mx.random.randint(0, 13, (1, 64)), mx.array([[7, 0]]),
                       mx.array([[[0, 8], [1, 16], [0, 0]]]), mx.array([[True, True, False]]))

    def test_budget_and_matched_initialization(self):
        mx.random.seed(41)
        control = CompactReplyControl()
        mx.random.seed(41)
        model = CompactReply()
        self.assertEqual(count_params(control), 492_891)
        self.assertEqual(count_params(model), 469_851)
        self.assertLessEqual(count_params(model), 942_057 // 2)
        for net, hidden in ((control, 192), (model, 172)):
            self.assertEqual((net.cfg.layers, len(net.blocks), net.passes), (4, 4, 2))
            self.assertEqual(net.cfg.mlp_mult * net.cfg.dim, hidden)
            for block in net.blocks:
                self.assertEqual(block.up.weight.shape, (2 * hidden, 96))
                self.assertEqual(block.down.weight.shape, (96, hidden))
        # Residual outputs start at zero, so the narrower model agrees exactly.
        for a, b in zip(control(*self.inputs), model(*self.inputs)):
            self.assertTrue(mx.array_equal(a, b).item())

    def test_recurrence_and_refinement(self):
        for cls in (CompactReplyControl, CompactReply):
            with self.assertRaises(ValueError):
                cls(passes=0)
            model = cls(passes=1)
            # Make both otherwise zero-initialized paths visible without training.
            model.blocks[-1].down.weight = mx.random.normal(model.blocks[-1].down.weight.shape) * .01
            model.delta.weight = mx.ones_like(model.delta.weight)
            single = model(*self.inputs)[0]
            model.passes = 2
            logits, value, reply = model(*self.inputs)
            direct, v, axes = model(*self.inputs, refine=False)
            self.assertFalse(mx.array_equal(single, logits).item())
            self.assertFalse(mx.array_equal(direct, logits).item())
            self.assertTrue(mx.array_equal(v, value).item())
            self.assertTrue(mx.array_equal(axes, reply).item())
            self.assertEqual(logits[0, 2].item(), -1e9)
            self.assertEqual(direct[0, 2].item(), -1e9)

    def test_mixed_precision(self):
        for cls in (CompactReplyControl, CompactReply):
            model = cls()
            master = model.parameters()
            model.update(compute_weights(master, "bf16"))
            self.assertTrue(all(t.dtype == mx.float32 for _, t in tree_flatten(master)))
            self.assertEqual(model.blocks[0].up.weight.dtype, mx.bfloat16)
            self.assertEqual(model.templates.weight.dtype, mx.bfloat16)
            outputs = model(*self.inputs)
            self.assertEqual([t.shape for t in outputs], [(1, 3), (1,), (1, 3, 2, 64)])
            for t in outputs:
                self.assertEqual(t.dtype, mx.float32)
                self.assertTrue(mx.isfinite(t).all().item())
