from pathlib import Path
import sys
import tempfile
import unittest

import chess
import mlx.core as mx
import numpy as np

from gep.data import build

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import recall_trial as trial
finally:
    sys.path.pop(0)


class RecallTrialTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))

    def test_candidate_term_uses_teacher_mass(self):
        raw = mx.array([[.2, 1., -.5, -1e9]])
        indices = mx.array([[2, 0]])
        targets = mx.array([[.25, .5, .25, 0.]])

        def loss(scores, *extra):
            return trial.loss(lambda *args: (scores,), None, None, None, None, targets, *extra)

        other = mx.array([[0., 1., 0., 0.]])
        np.testing.assert_allclose(loss(raw, indices, other), loss(raw))
        teacher = mx.array([[.1, .6, .3, 0.]])
        delta = mx.grad(lambda z: loss(z, indices, teacher) - loss(z))(raw)
        first = .5 * (.4 / (1. + np.exp(-.7)) - .1)
        np.testing.assert_allclose(delta, [[first, 0., -first, 0.]], atol=1e-6)

    def test_new_order_preserves_subset_and_labels(self):
        board = chess.Board()
        positions = []
        for first in list(board.legal_moves)[:6]:
            board.push(first)
            for second in list(board.legal_moves)[:4]:
                board.push(second)
                positions.append(board.fen())
                board.pop()
            board.pop()
        data, _ = build(positions, supervised=False)
        scores = np.full((24, 80), -1., dtype=np.float32)
        scores[:, 0] = .5
        scores[:, 1] = .5 + np.arange(24) * .001
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shard.npz"
            np.savez(path, **{k: data[k] for k in ("x", "aux", "m", "count")}, score=scores)
            inputs, p, normal = trial.sample(path, 16, True)
            _, q, shuffled = trial.sample(path, 16, True, order_seed=171202)
        self.assertNotEqual(normal, shuffled)
        order = np.random.default_rng(171202).permutation(16)
        np.testing.assert_array_equal(np.asarray(p)[order], q)
        np.testing.assert_allclose(p.sum(axis=1), np.ones(16), atol=1e-6)
        self.assertFalse(mx.any(p * ~inputs[-1]).item())
        self.assertFalse(mx.any(p[:, 2:]).item())
