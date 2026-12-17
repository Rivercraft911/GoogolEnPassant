import unittest

import chess
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from gep.models.baseline import PawnBaseline
from gep.board import encode_boards, legal_moves
from gep.models.backbone import count_params
from gep.training.core import loss_fn


class BaselineTests(unittest.TestCase):
    def test_full_policy_and_legal_candidates(self):
        boards = [chess.Board(), chess.Board()]
        boards[1].push_uci("e2e4")
        pieces, aux, flips = encode_boards(boards)
        ids = [[i for i, _ in legal_moves(b, f)] for b, f in zip(boards, flips)]
        moves = np.zeros((2, 80, 2), np.uint8)
        moves[:, :20] = np.stack(np.divmod(ids, 64), axis=-1)
        with mx.stream(mx.cpu):
            model = PawnBaseline()
            self.assertEqual(count_params(model), 942057)
            x, a = mx.array(pieces), mx.array(aux)
            full, value = model.full_logits(x, a)
            self.assertEqual(full.shape, (2, 4096))
            self.assertEqual(value.shape, (2,))
            expected = np.take_along_axis(np.asarray(full), np.array(ids), axis=1)
            for width in (1, 20, 80):
                mask = mx.broadcast_to(mx.arange(width) < 20, (2, width))
                p, v, reply = model(x, a, mx.array(moves[:, :width]), mask)
                self.assertIsNone(reply)
                np.testing.assert_array_equal(v, value)
                np.testing.assert_array_equal(p[:, :20], expected[:, :width])
                np.testing.assert_array_equal(p[:, 20:], -1e9)

    def test_matched_loss_backpropagates(self):
        with mx.stream(mx.cpu):
            model = PawnBaseline()
            pieces, aux, _ = encode_boards([chess.Board()])
            moves = mx.array([[[12, 28], [11, 27], [0, 0]]])
            loss, g = nn.value_and_grad(model, loss_fn)(
                model, mx.array(pieces), mx.array(aux), moves, mx.array([[True, True, False]]),
                mx.array([[0.8, 0.2, 0.0]]), mx.array([0.6]),
            )
            self.assertTrue(mx.isfinite(loss).item())
            for name in ("pq", "pk", "v3"):
                self.assertGreater(mx.abs(g[name]["weight"]).sum().item(), 0)
