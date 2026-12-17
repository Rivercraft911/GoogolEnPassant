import unittest

import chess
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from benchmarks.models.echo3 import Echo3
from gep.board import encode_boards
from gep.models.backbone import count_params
from gep.models.echo import EchoModel


class Echo3Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(6001)
        self.parent = EchoModel()
        # Give the two board passes different endpoint features.
        for block in self.parent.blocks:
            block.proj.weight = .02 * mx.random.normal(block.proj.weight.shape)
        self.parent.eval()
        self.net = Echo3.from_echo(self.parent)
        pieces, aux, _ = encode_boards([
            chess.Board("7k/P7/8/8/8/8/8/4K3 w - - 12 25"), chess.Board()
        ])
        self.board = mx.array(pieces), mx.array(aux)
        self.moves = mx.array([
            [[48, 56, p] for p in (5, 2, 3, 4)] + [[4, 12, 0]],
            [[12, 28, 0], [11, 27, 0], [6, 21, 0], [-1, 99, 10], [90, -8, -1]],
        ])
        self.legal = mx.arange(5)[None] < mx.array([[5], [3]])
        self.history = mx.array([[.12, .5], [0., 0.]])
        self.batch = *self.board, self.moves, self.legal, self.history

    def test_warm_start(self):
        self.assertFalse(self.net.training)
        self.assertEqual(count_params(self.net), 470700)
        self.assertLessEqual(count_params(self.net), 471028)
        params = dict(tree_flatten(self.net.parameters()))
        self.assertTrue(all(p.dtype == mx.float32 for p in params.values()))
        for key, weight in tree_flatten(self.parent.parameters()):
            np.testing.assert_array_equal(params[key], weight)
        logits, value, wdl = self.net(*self.batch)
        expected, base, _ = self.parent(*self.board, self.moves[..., :2], self.legal)
        penalty = mx.array([[0., 6., 6., 6., 0.], [0.] * 5])
        np.testing.assert_array_equal(logits, expected - penalty)
        np.testing.assert_array_equal(value, base)
        np.testing.assert_array_equal(wdl, np.zeros((2, 5, 3)))
        self.net.pq.weight[0, 0] = 7.
        self.assertNotEqual(self.parent.pq.weight[0, 0].item(), 7.)
        with self.assertRaises(ValueError):
            Echo3.from_echo(self.net)

    def test_state_and_context(self):
        # Open the zero-initialized projection to isolate the 16 state channels.
        self.net.wdl.weight[:, :16] = mx.random.normal((3, 16))
        control = Echo3.from_echo(self.parent, recurrent=False)
        control.load_weights(tree_flatten(self.net.parameters()), strict=True)
        logits, value, wdl = self.net(*self.batch)
        single, other, reset = control(*self.batch)
        np.testing.assert_array_equal(value, other)
        self.assertGreater(mx.abs(logits - single).max().item(), 1e-5)
        self.assertEqual(len(np.unique(np.asarray(wdl[0, :4]), axis=0)), 4)
        for field in range(2):
            history = self.history + mx.eye(2)[field]
            changed = self.net(*self.batch[:-1], history)[2]
            self.assertGreater(mx.abs(wdl - changed).max().item(), 1e-5)

        # Resetting the state must match reading just the last board.
        board = self.parent.features(*self.board)[0]
        start = control.pq(board[self.moves[0, :, 0]])
        end = control.pk(board[self.moves[0, :, 1]])
        context = control.promotion(mx.array([4, 1, 2, 3, 0])) + control.history(self.history)[0]
        state = context + mx.tanh(control.transition(mx.concatenate([start, end, context], -1)))
        np.testing.assert_allclose(reset[0], state @ control.wdl.weight[:, :16].T, atol=2e-6)

    def test_move_order_padding_and_policy_correction(self):
        prior, base, _ = self.net(*self.batch)
        self.net.wdl.weight = .1 * mx.random.normal(self.net.wdl.weight.shape)
        logits, value, wdl = self.net(*self.batch)
        np.testing.assert_array_equal(value, base)
        np.testing.assert_allclose(logits, prior + (wdl[..., 2] - wdl[..., 0]), atol=1e-6)
        order = mx.array([3, 1, 4, 2, 0])
        padded = mx.concatenate([self.moves[:, order], mx.full((2, 1, 3), 999)], axis=1)
        mask = mx.concatenate([self.legal[:, order], mx.zeros((2, 1), mx.bool_)], axis=1)
        scores, new_value, new_wdl = self.net(*self.board, padded, mask, self.history)
        np.testing.assert_allclose(scores[:, :-1], logits[:, order], atol=2e-6)
        np.testing.assert_allclose(new_wdl[:, :-1], wdl[:, order], atol=2e-6)
        np.testing.assert_array_equal(new_value, base)
        self.assertTrue(mx.all(mx.where(mask, True, scores == -1e9)).item())
        self.assertTrue(mx.all(mx.where(mask[..., None], True, new_wdl == 0)).item())

    def test_compiled_wdl_gradients(self):
        def loss(net, *batch):
            _, _, wdl = net(*batch)
            return -nn.log_softmax(wdl, axis=-1)[0, 0, 2]

        calculate = nn.value_and_grad(self.net, loss)

        @mx.compile
        def gradients(params, *batch):
            self.net.update(params)
            return calculate(self.net, *batch)

        params = self.net.parameters()
        initial, grads = gradients(params, *self.batch)
        self.assertAlmostEqual(initial.item(), np.log(3.), places=6)
        self.assertGreater(mx.abs(grads["wdl"]["weight"]).max().item(), 0.)
        params["wdl"]["weight"] = .1 * mx.random.normal((3, 49))
        _, grads = gradients(params, *self.batch)
        flat = dict(tree_flatten(grads))
        self.assertTrue(mx.stack([mx.isfinite(g).all() for g in flat.values()]).all().item())
        for name in ("transition", "history", "promotion", "judge", "pq", "pk", "v3"):
            self.assertGreater(mx.abs(flat[name + ".weight"]).max().item(), 0., name)
