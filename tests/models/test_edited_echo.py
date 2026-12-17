"""Synthetic checks for the candidate-specific first-read changes."""
import unittest

import chess
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map
import numpy as np

from benchmarks.models.edited_echo import EditedEcho, make_edits
from gep.board import encode_fen, legal_moves
from gep.models.backbone import count_params
from gep.models.echo import EchoModel
from gep.training.scale_core import compute_weights


POSITIONS = (
    chess.STARTING_FEN,
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1",
    "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    "2r1k3/3P4/8/8/8/8/8/3K4 w - - 0 1",
)


def sample():
    n = len(POSITIONS)
    pieces = np.zeros((n, 64), dtype=np.int32)
    aux = np.zeros((n, 2), dtype=np.int32)
    moves = np.full((n, 32, 2), 9999, dtype=np.int32)
    legal = np.zeros((n, 32), dtype=bool)
    expected = {}
    for i, fen in enumerate(POSITIONS):
        board = chess.Board(fen)
        x, castle, ep, flip = encode_fen(fen)
        pieces[i], aux[i] = x, (castle, ep)
        for j, (code, move) in enumerate(legal_moves(board, flip)):
            moves[i, j] = divmod(code, 64)
            legal[i, j] = True
            child = board.copy()
            child.push(move)
            child.turn = board.turn
            expected[i, j] = encode_fen(child.fen())[0]
    return (pieces, aux, moves, legal), expected


class EditTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(2401)
        self.arrays, self.expected = sample()
        p, _, m, live = self.arrays
        self.edits = make_edits(p, m, live)
        self.inputs = tuple(map(mx.array, self.arrays + self.edits))

    def test_reconstruct_every_post_move_board(self):
        p, _, _, live = self.arrays
        idx, after, valid = self.edits
        self.assertFalse(valid[~live].any())
        self.assertFalse(idx[~live].any())
        self.assertFalse(after[~live].any())
        for (i, j), want in self.expected.items():
            x = p[i].copy()
            sq = idx[i, j][valid[i, j]]
            self.assertEqual(len(sq), np.count_nonzero(p[i] != want))
            x[sq] = after[i, j][valid[i, j]]
            np.testing.assert_array_equal(x, want)

    def test_input_contract(self):
        p, _, m, live = self.arrays
        with self.assertRaises(ValueError):
            make_edits(p, m[:, :, 0], live)
        m[0, 0] = (-1, 66)
        with self.assertRaises(ValueError):
            make_edits(p, m, live)
        with self.assertRaises(ValueError):
            EditedEcho(mode="unsupported")

    def test_zero_init_and_gradient(self):
        parent = EchoModel()
        expected = parent(*self.inputs[:4])
        for mode in ("plain", "raw", "normalized"):
            model = EditedEcho(mode=mode)
            model.update(parent.parameters())
            self.assertEqual(count_params(model), 470166)
            for a, b in zip(model(*self.inputs), expected, strict=True):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

            def loss(net):
                out = net(*self.inputs)[0]
                target = mx.zeros((len(POSITIONS),), mx.int32)
                return nn.losses.cross_entropy(out, target, reduction="mean")

            _, g = nn.value_and_grad(model, loss)(model)
            up_norm = float(mx.linalg.norm(g["up"]["weight"]))
            self.assertTrue(np.isfinite(up_norm))
            self.assertEqual(up_norm == 0, mode == "plain")
            self.assertEqual(float(mx.linalg.norm(g["down"]["weight"])), 0)

    def test_bf16_second_step_reaches_both_projections(self):
        def loss(net):
            logits = net(*self.inputs)[0]
            target = mx.zeros((len(POSITIONS),), mx.int32)
            return nn.losses.cross_entropy(logits, target, reduction="mean")

        for mode in ("raw", "normalized"):
            model = EditedEcho(mode)
            master = model.parameters()
            step = nn.value_and_grad(model, loss)
            for i in range(2):
                # Match the trainer's BF16 blocks and FP32 heads and master weights.
                model.update(compute_weights(master, "bf16"))
                self.assertEqual(model.blocks[0].qkv.weight.dtype, mx.bfloat16)
                value, grad = step(model)
                self.assertTrue(mx.isfinite(value).item())
                finite = [mx.isfinite(v).all() for _, v in tree_flatten(grad)]
                self.assertTrue(mx.stack(finite).all().item())
                self.assertGreater(float(mx.linalg.norm(grad["up"]["weight"])), 0)
                down = float(mx.linalg.norm(grad["down"]["weight"]))
                self.assertEqual(down == 0, i == 0)
                master = tree_map(lambda w, g: w - 0.05 * g.astype(mx.float32), master, grad)
                mx.eval(master)

    def test_sentinels_in_unused_edit_slots(self):
        p, aux, moves, legal, idx, after, valid = self.inputs
        model = EditedEcho()
        model.up.weight = mx.random.normal(model.up.weight.shape)
        for mode in ("raw", "normalized"):
            model.mode = mode
            none = mx.zeros_like(valid)
            for active, live in ((valid, legal), (none, legal), (none, mx.zeros_like(legal))):
                expected = model(p, aux, moves, live, idx, after, active)
                # Even a stale mask on a padded move must not expose its indices.
                sentinel = mx.array([-2**30, 2**30, -2**30, 2**30])
                actual = model(p, aux, moves, live, mx.where(active, idx, sentinel),
                               mx.where(active, after, -sentinel), active | ~live[..., None])
                for clean, padded in zip(expected, actual, strict=True):
                    np.testing.assert_array_equal(np.asarray(clean), np.asarray(padded))

    def test_normalization_excludes_padding_and_caps_gain(self):
        model = EditedEcho(mode="raw")
        model.up.weight = mx.random.normal(model.up.weight.shape)
        # Move a pawn from 12 to 28. Two masked slots point at square 0,
        # which has high attention and should not affect the denominator.
        pieces = mx.array([[0] * 12 + [1] + [0] * 51])
        edits = make_edits(np.asarray(pieces), np.array([[[12, 28]]]), np.array([[True]]))
        idx, after, mask = map(mx.array, edits)
        attn = np.zeros((1, 2, 1, 64), dtype=np.float32)
        attn[0, 0, 0, [0, 12, 28]] = [0.5, 0.4, 0.1]
        attn[0, 1, 0, [0, 12, 28]] = [0.991, 0.008, 0.001]
        args = (pieces, mx.array(attn), idx, after, mask)
        raw = model._edit(*args)
        model.mode = "normalized"
        normalized = model._edit(*args)
        for head, factor in enumerate((2, 64)):
            self.assertGreater(float(mx.linalg.norm(raw[:, head])), 0)
            np.testing.assert_allclose(np.asarray(normalized[:, head]),
                                       np.asarray(raw[:, head] * factor), atol=1e-6)

    def test_permutation_and_mask(self):
        model = EditedEcho(mode="normalized")
        model.up.weight = mx.random.normal(model.up.weight.shape)
        p, aux, m, legal, idx, after, valid = self.inputs
        ref, _, reply = model(*self.inputs)
        permuted = tuple(t[:, ::-1] for t in self.inputs[2:])
        alt, _, answers = model(p, aux, *permuted)
        np.testing.assert_allclose(np.asarray(ref), np.asarray(alt[:, ::-1]), atol=1e-5)
        np.testing.assert_allclose(np.asarray(reply), np.asarray(answers[:, ::-1]), atol=1e-5)
        # Masked extra slots must not change normalization.
        alt, _, _ = model(p, aux, m, legal, mx.where(valid, idx, 30),
                          mx.where(valid, after, 5), valid)
        np.testing.assert_array_equal(np.asarray(ref), np.asarray(alt))
        # The plain control counts parameters identically but bypasses them.
        model.mode = "plain"
        plain = model(*self.inputs)[0]
        self.assertGreater(float(mx.max(mx.abs(ref - plain))), 0)


if __name__ == "__main__":
    unittest.main()
