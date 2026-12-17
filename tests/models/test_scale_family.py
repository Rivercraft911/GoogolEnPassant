"""Budget, legal-move and independent-block checks for the Echo size comparison."""

import unittest

import chess
import mlx.core as mx
import numpy as np

from benchmarks.models.scale_family import SPECS, build
from gep.board import encode_fen
from gep.models.backbone import count_params


class ScaleFamilyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(2601)
        p, castle, ep, _ = encode_fen(chess.STARTING_FEN)
        self.inputs = (mx.array(p[None], mx.int32), mx.array([[castle, ep]]),
                       mx.array([[[12, 28], [6, 21], [900, 900]]]),
                       mx.array([[True, True, False]]))

    def test_counts_depth_and_outputs(self):
        expected = {
            "echo": (469142, 8), "once": (469142, 4), "repeat": (469142, 16),
            "half": (496790, 8), "untied": (882614, 8), "deep": (985982, 9),
            "wide": (982214, 8), "teacher": (9922566, 14),
        }
        self.assertEqual(set(expected), set(SPECS))
        for name, (parameters, depth) in expected.items():
            with self.subTest(name=name):
                model = build(name)
                self.assertEqual(count_params(model), parameters)
                self.assertEqual(len(model.blocks) * model.passes, depth)
                logits, value, reply = model(*self.inputs)
                self.assertEqual(logits.shape, (1, 3))
                self.assertEqual(value.shape, (1,))
                self.assertEqual(reply.shape, (1, 3, 2, 64))
                self.assertLess(logits[0, 2].item(), -1e8)
                for tensor in (logits, value, reply):
                    self.assertTrue(mx.isfinite(tensor).all().item())

    def test_untie_nontrivial_parent(self):
        parent = build("echo")
        # New blocks start at identity. Populate both output branches to
        # ensure a missing copy of the second pass would change predictions.
        for block in parent.blocks:
            for layer in (block.proj, block.down):
                layer.weight = mx.random.normal(layer.weight.shape) * 0.03
        reference = parent(*self.inputs)
        for name in ("untied", "deep"):
            with self.subTest(name=name):
                model = build(name, parent=parent)
                for got, want in zip(model(*self.inputs), reference, strict=True):
                    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
                self.assertEqual(len({id(b) for b in model.blocks}), len(model.blocks))
                self.assertIsNot(model.blocks[0], parent.blocks[0])
                self.assertIsNot(model.blocks[4].qkv, model.blocks[0].qkv)
                old = parent.blocks[0].qkv.weight
                model.blocks[4].qkv.weight = mx.zeros_like(old)
                np.testing.assert_array_equal(np.asarray(model.blocks[0].qkv.weight),
                                              np.asarray(old))
                self.assertEqual(len(parent.blocks), 4)
                self.assertEqual(parent.cfg.layers, 4)

    def test_invalid_comparisons(self):
        with self.assertRaises(ValueError):
            build("untide")
        with self.assertRaises(ValueError):
            build("wide", parent=build("echo"))
        parent = build("echo")
        parent.query.weight = parent.query.weight.T
        for source in (object(), build("once"), build("repeat"), parent):
            with self.assertRaises(ValueError):
                build("untied", parent=source)
