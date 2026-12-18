import tempfile
from pathlib import Path
import unittest

import chess
import mlx.core as mx
import numpy as np

from benchmarks.data import rev2_future as data
from benchmarks.models.future_value import FutureValueStudent
from benchmarks.models.rev2 import build
from benchmarks.training import rev2_future as training
from benchmarks.training.rev2_adapt import predict
from gep.models.backbone import count_params
from tests.data.test_rev2_steps import archive


class FutureStudy(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        archive(self.path)
        mx.random.seed(6303)

    def test_immediate_and_reply_mates_use_the_root_mover(self):
        b = chess.Board()
        b.push_uci("f2f3")
        b.push_uci("e7e5")
        line = dict(moves=["g2g4", "d8h4"], result="0-1", reason="CHECKMATE")
        self.assertEqual(data.after_reply(b, "g2g4", line, np.zeros(3)), (None, 0.))
        b.push_uci("g2g4")
        line["moves"] = ["d8h4"]
        self.assertEqual(data.after_reply(b, "d8h4", line, np.ones(3)), (None, 1.))
        with self.assertRaisesRegex(ValueError, "terminal"):
            data.after_reply(b, "d8h4", line, np.zeros(3))
        with self.assertRaisesRegex(ValueError, "forced"):
            data.after_reply(b, "d8h5", line, np.ones(3))

    def test_replay_and_fold_after_synthetic_updates_at_both_sizes(self):
        pairs, states, seen, _, _ = data.replay(self.path, set(), lambda: None)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            data.replay(self.path, seen, lambda: None)
        for size, n in (("blunder", 469142), ("book", 982214)):
            root = build(size, "echo")
            root.eval()
            x, aux, live, result = states
            live[0, 0, :] = False
            result[0, 0, :] = .5
            panel = dict(pairs, **data.targets(root, pairs, states, lambda: None))
            np.testing.assert_array_equal(panel["live_count"], [[0, 2]])
            self.assertFalse(panel["vector"][0, 0].any())
            e = np.asarray(root.v3.weight[0])
            np.testing.assert_allclose(panel["vector"] @ e, 0, atol=1e-5)
            orig = predict(root, panel)
            for arm in training.ARMS:
                student = FutureValueStudent(root, size)
                np.testing.assert_array_equal(predict(student, panel), orig)
                result = training.adapt(student, panel, orig, arm, 16, np.array([0]), 1,
                                        .00003, lambda: None)
                self.assertEqual(result["steps"], 1)
                actual = predict(student, panel)
                self.assertGreater(mx.abs(student.projection).max().item(), 0.)
                folded = student.fold()
                self.assertEqual(count_params(folded), n)
                self.assertNotIn("projection", folded.parameters())
                np.testing.assert_allclose(actual, predict(folded, panel), rtol=2e-6, atol=2e-5)
                np.testing.assert_array_equal(predict(root, panel), orig)

    def test_shuffle_preserves_phase_support_and_scalar(self):
        panel = dict(endgame=np.array([True]*4 + [False]*4),
                     vector=np.arange(8*2*32).reshape(8, 2, 32),
                     live_count=np.array([[1, 2]]*8))
        shuffled = training.shuffled(panel, 77)
        self.assertFalse(np.array_equal(shuffled, panel["vector"]))
        for mask in (panel["endgame"], ~panel["endgame"]):
            np.testing.assert_array_equal(np.sort(shuffled[mask], axis=0), panel["vector"][mask])
        np.testing.assert_array_equal(training.shuffled(panel, 77), shuffled)
