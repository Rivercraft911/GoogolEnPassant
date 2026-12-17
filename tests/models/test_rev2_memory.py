"""Check the opposite-ray lookup and corner control against a direct board scan."""

import unittest

import chess
import mlx.core as mx
import mlx.nn as nn
import numpy as np

with mx.stream(mx.cpu):
    from benchmarks.models.rev2 import build
    from benchmarks.models.rev2_memory import _lookup, build_memory
    from benchmarks.training.rev2 import fingerprint
    from gep.board import encode_boards
    from gep.models.backbone import count_params, sightlines
    from gep.training.scale_core import compute_weights, policy_loss


def scan(board, square, step):
    rank, file = divmod(square, 8)
    while True:
        file += step[0]
        rank += step[1]
        if not (0 <= file < 8 and 0 <= rank < 8):
            return 0
        if board[rank * 8 + file]:
            return board[rank * 8 + file]


class Rev2MemoryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        x, aux, _ = encode_boards([chess.Board()])
        self.batch = (mx.array(x), mx.array(aux), mx.array([[[12, 28], [6, 21], [999, -1]]]),
                      mx.array([[True, True, False]]))

    def test_ray_codes_and_gradient_counts(self):
        rng = np.random.default_rng(6101)
        boards = rng.integers(1, 13, size=(5, 64), dtype=np.int32)
        boards[0] = 0
        boards[1:4] *= rng.random((3, 64)) < .35
        x = mx.array(boards)
        masks = sightlines(x)
        table = np.arange(1, 577, dtype=np.float32).reshape(288, 2)
        w, e, s, n = (-1, 0), (1, 0), (0, -1), (0, 1)
        sw, ne, se, nw = (-1, -1), (1, 1), (1, -1), (-1, 1)
        for variant, axes in [
            ("memory", [(w, e), (s, n), (sw, ne), (se, nw)]),
            ("corner", [(w, n), (s, e), (sw, nw), (se, ne)]),
        ]:
            expected = np.zeros((len(boards), 64, 8))
            counts = np.zeros_like(table)
            for b, board in enumerate(boards):
                for square in range(64):
                    for a, (first, second) in enumerate(axes):
                        u, v = scan(board, square, first), scan(board, square, second)
                        if u and v:
                            row = 144 * (a // 2) + 12 * (u - 1) + (v - 1)
                            expected[b, square, 2 * a:2 * a + 2] = table[row]
                            counts[row] += 1
            got = _lookup(x, masks, mx.array(table), variant)
            grad = mx.grad(lambda t: _lookup(x, masks, t, variant).sum())(mx.array(table))
            np.testing.assert_array_equal(got, expected)
            np.testing.assert_array_equal(grad, counts)

    def test_all_sizes_start_as_echo(self):
        for size in ("blunder", "book", "holyhell"):
            mx.random.seed(6101)
            parent = build(size, "echo")
            common = fingerprint(parent.parameters(), common=True)
            expected = parent(*self.batch)
            for variant in ("memory", "corner"):
                with self.subTest(size=size, variant=variant):
                    mx.random.seed(6101)
                    model = build_memory(size, variant)
                    self.assertEqual(count_params(model), count_params(parent) + 576)
                    self.assertEqual(fingerprint(model.parameters(), common=True), common)
                    for got, want in zip(model(*self.batch), expected, strict=True):
                        np.testing.assert_array_equal(got, want)
        with self.assertRaises(ValueError):
            build_memory("bad", "memory")
        with self.assertRaises(ValueError):
            build_memory("blunder", "bad")

    def test_compiled_bf16_gradients_and_active_control(self):
        def loss(net):
            return policy_loss(net, *self.batch, mx.array([[1., 0., 0.]]), mx.array([.4]), full=False)

        mx.random.seed(6103)
        active = mx.random.normal((288, 2))
        logits = []
        for variant in ("memory", "corner"):
            mx.random.seed(6102)
            model = build_memory("blunder", variant)
            calculate = nn.value_and_grad(model, loss)

            @mx.compile
            def gradients(master):
                model.update(compute_weights(master, "bf16"))
                return calculate(model)

            params = model.parameters()
            (total, _), grads = gradients(params)
            grad = grads["experiment_pairs"]
            self.assertTrue(mx.isfinite(total).item())
            self.assertTrue(mx.isfinite(grad).all().item())
            self.assertGreater(mx.abs(grad).max().item(), 0.)
            model.update(compute_weights(params, "bf16"))
            model.experiment_pairs = active
            logits.append(model(*self.batch)[0])
        self.assertGreater(mx.abs(logits[0] - logits[1]).max().item(), 1e-6)
