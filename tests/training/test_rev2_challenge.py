from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import numpy as np

from benchmarks.selfplay.rev2_pairs import inputs
from benchmarks.training import rev2_challenge as challenge
from benchmarks.training.rev2 import build, load_model, read
from benchmarks.training.rev2_adapt import predict
from gep.training.core import digest, save_json


class ChallengeTest(unittest.TestCase):
    def test_orientation_magnitude_and_draws(self):
        y = np.full((4, 4, 2, 2), .5)
        y[:2, :, 0] = 1.
        y[2, 0, 0, 0] = 0.
        slots = np.array([0, 1, 1, 0], dtype=np.uint8)
        actual = challenge.targets(y, slots, "outcome")
        imitate = challenge.targets(y, slots, "imitate")
        np.testing.assert_array_equal(actual, [.75, .75, .46875, .5])
        np.testing.assert_array_equal(imitate, [.25, .75, .53125, .5])
        np.testing.assert_array_equal(challenge.targets(y, slots, "reverse"), 1. - actual)
        with self.assertRaises(ValueError):
            challenge.targets(y[:, :-1], slots, "outcome")
        y[0, 0, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            challenge.targets(y, slots, "imitate")

    def test_check_both_greedy_proposals(self):
        pack = dict(legal=np.array([[True, True, False]]), student=np.array([0]),
                    indices=np.array([[0, 1]]))
        a, b = np.array([[2., 0., 8.]]), np.array([[2., 3., 8.]])
        challenge.check_proposals(pack, a, b)
        for indices in ([[1, 0]], [[1, 1]], [[1, 2]], [[-1, 1]]):
            with self.assertRaises(ValueError):
                challenge.check_proposals(dict(pack, indices=np.array(indices)), a, b)
        with self.assertRaises(ValueError):
            challenge.check_proposals(pack, a, a)

    def test_fit_and_reload_all_three_arms(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mx.stream(mx.cpu))
        self.enterContext(redirect_stdout(StringIO()))
        parent, teacher, data = (root / s for s in ("frozen.safetensors", "teacher", "trial.npz"))
        teacher.write_bytes(b"fixture")
        net = build("blunder", "echo")
        net.save_weights(str(parent))
        save_json(parent.with_suffix(".json"), dict(inference="rev2", variant="echo", size="blunder",
                  seed=6211, positions=10_000_000, params=469142, passes=2, weights_sha256=digest(parent)))
        boards = [chess.Board(), chess.Board()]
        boards[1].push_uci("e2e4")
        pack, _ = inputs(boards)
        picks = predict(load_model(parent), pack).argmax(1)
        indices = np.column_stack([picks, (picks + 1) % pack["legal"].sum(1)]).astype(np.int32)
        scores = np.zeros_like(pack["legal"], dtype=np.float32)
        scores[np.arange(2), indices[:, 1]] = 1.
        terminal = np.zeros((2, 4, 2, 2))
        terminal[0, :, 0] = 1.
        terminal[1, :, 1] = 1.
        np.savez(data, **pack, indices=indices, student=np.zeros(2, dtype=np.int32),
                 game=np.array([1, 2]), terminal=terminal)
        save_json(data.with_suffix(".json"), dict(student_sha256=digest(parent),
                  teacher_sha256=digest(teacher), sha256=digest(data)))
        self.enterContext(patch.object(challenge, "L1", digest(teacher)))
        self.enterContext(patch.object(challenge, "l1_long", return_value=lambda *args: (scores,)))
        for _ in range(2):
            challenge.run(parent, teacher, data, root, [6241], lambda: None)
        orders = []
        for arm in challenge.ARMS:
            out = root / f"blunder-{arm}-6241/model.safetensors"
            self.assertEqual(load_model(out).passes, 2)
            orders.append(read(out.with_suffix(".json"))["order"])
        self.assertEqual(len(set(orders)), 1)
