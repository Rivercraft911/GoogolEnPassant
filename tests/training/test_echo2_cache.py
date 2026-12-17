import tempfile
import unittest
from pathlib import Path

import chess
import mlx.core as mx
import numpy as np

from benchmarks.data.teacher_cache import compiled_teacher, legal_targets
from benchmarks.models.echo2 import compare_moves
from benchmarks.training.echo2_cache import cache, fit_pair, from_echo, objective
from gep.models.echo import EchoModel
from gep.training.core import labeled
from tests.training.test_echo2 import sample


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        board = chess.Board()
        boards = [board.copy()]
        for move in "d4 Nf6 c4 e6".split():
            board.push_san(move)
            boards.append(board.copy())
        self.data = sample(boards)

    def test_teacher_masks_padding_and_keeps_partial_batches(self):
        def mock(p, a):
            return mx.broadcast_to(mx.arange(4096, dtype=mx.float32).reshape(64, 64)
                                   / 1000, (len(p), 64, 64))

        scores = legal_targets(compiled_teacher(mock), self.data, batch=2)
        for i, count in enumerate(self.data["count"]):
            m = self.data["m"][i, :count].astype(int)
            mass = np.exp((m[:, 0] * 64 + m[:, 1]) / 1000)
            np.testing.assert_allclose(scores[i, :count], mass / mass.sum(), atol=1e-6)
            self.assertFalse(scores[i, count:].any())
        bad = compiled_teacher(lambda p, a: mx.ones((len(p), 4096)))
        with self.assertRaises(ValueError):
            legal_targets(bad, self.data)

    def test_cache_agrees_with_live_logits_and_pair_gradient(self):
        mx.random.seed(5701)
        np.savez(self.root / "train.npz", **self.data)
        train = labeled(self.root / "train.npz")
        legal, targets = train[3:5]
        parent = EchoModel()
        path = self.root / "echo.safetensors"
        parent.save_weights(str(path))
        player = from_echo(path)
        original = parent(*train[:4])[0]
        np.testing.assert_array_equal(player(*train[:4])[0], original)
        frozen = cache(player, train, batch=2)
        pair, losses = fit_pair(frozen, legal, targets, seed=22, batch=2)
        self.assertEqual(len(losses), 3)
        self.assertGreater(mx.abs(pair).max().item(), 0)
        player.pair = pair
        pred = frozen[1] + compare_moves(*frozen, legal, pair, "policy")
        np.testing.assert_allclose(player(*train[:4])[0], pred, atol=2e-6)

        def loss(w):
            player.pair = w
            z = player(*train[:4])[0]
            return (mx.logsumexp(z, axis=1) - (targets * z).sum(axis=1)).mean()

        actual = mx.grad(objective)(pair, *frozen, legal, targets)
        np.testing.assert_allclose(actual, mx.grad(loss)(pair), atol=1e-6)
        player.pair = pair
        player.save_weights(str(path))
        with self.assertRaises(ValueError):
            from_echo(path)
