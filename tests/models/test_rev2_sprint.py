import unittest

import chess
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from benchmarks.models.rev2 import SPRINT, build
from benchmarks.models.rev2_sprint import _neighbors
from benchmarks.training.rev2 import fingerprint
from gep.board import encode_boards
from gep.models.backbone import count_params
from gep.training.scale_core import compute_weights, policy_loss


class SprintTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        board = chess.Board()
        x, aux, _ = encode_boards([board, board])
        moves = mx.array([[[1, 16], [1, 18], [10, 18], [12, 28], [-4, 72]]] * 2)
        legal = mx.array([[True] * 4 + [False], [False] * 5])
        self.args = mx.array(x), mx.array(aux), moves, legal

    def test_parameters_and_matched_initial_decisions(self):
        for size, limit in (("blunder", 471028), ("book", 999999)):
            for variant in SPRINT:
                with self.subTest(size=size, variant=variant):
                    mx.random.seed(112)
                    model = build(size, variant)
                    self.assertLessEqual(count_params(model), limit)
                    init = fingerprint(model.parameters(), common=True)
                    if variant == "echo":
                        expected = init
                        outputs = model(*self.args)
                    self.assertEqual(init, expected)
                    hidden_outputs = model(*self.args, with_hidden=True)
                    self.assertEqual(hidden_outputs[3].shape, (2, 5, 32))
                    for a, b in zip(hidden_outputs[:3], model(*self.args), strict=True):
                        np.testing.assert_array_equal(a, b)
                    for actual, ref in zip(model(*self.args), outputs, strict=True):
                        np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=1e-6)

    def test_endpoint_attention_ignores_padding_and_self(self):
        rows = np.asarray(_neighbors(*self.args[2:]))
        expected = np.zeros_like(rows)
        expected[0, [0, 1, 1, 2], [1, 0, 2, 1]] = True
        np.testing.assert_array_equal(rows, expected)
        model = build("blunder", "endpoints")
        model.experiment_diff = mx.eye(32)
        ref = model(*self.args)[0]
        perm = mx.array([4, 3, 2, 1, 0])
        x, aux, m, legal = self.args
        actual = model(x, aux, m[:, perm], legal[:, perm])[0]
        np.testing.assert_allclose(actual[:, perm], ref, rtol=1e-5, atol=1e-6)
        model.experiment_diff = mx.zeros((32, 32))
        baseline = model(*self.args)[0]
        np.testing.assert_array_equal(baseline[:, 3:], ref[:, 3:])
        self.assertGreater(mx.max(mx.abs(ref - baseline)).item(), 0.)

    def test_bf16_finite_gradients_and_active_paths(self):
        x, aux, moves, _ = self.args
        legal = mx.array([[True] * 4 + [False]] * 2)
        targets = mx.array([[1., 0., 0., 0., 0.]] * 2)

        def loss(model):
            return policy_loss(model, x, aux, moves, legal, targets, mx.zeros(2), full=False)[0]

        for variant in SPRINT[2:]:
            with self.subTest(variant=variant):
                mx.random.seed(671)
                m = build("blunder", variant)
                m.update(compute_weights(m.parameters(), "bf16"))
                get_grad = nn.value_and_grad(m, loss)
                value, gradients = get_grad(m)
                self.assertTrue(mx.isfinite(value).item())
                weights = dict(tree_flatten(gradients))
                self.assertTrue(mx.stack([mx.isfinite(v).all() for v in weights.values()]).all().item())
                extras = [v for k, v in weights.items() if k.startswith("experiment_")]
                self.assertGreater(max(mx.max(mx.abs(v)).item() for v in extras), 0.)
                # Start closed, then check the parameters behind the zero-initialized gate.
                if variant == "registers":
                    m.experiment_write = mx.full(m.experiment_write.shape, .25)
                elif variant == "endpoints":
                    m.experiment_diff = mx.eye(32)
                else:
                    continue
                _, grad = get_grad(m)
                for key, v in tree_flatten(grad):
                    if key.startswith("experiment_"):
                        self.assertGreater(mx.max(mx.abs(v)).item(), 0., key)
