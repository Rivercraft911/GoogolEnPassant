import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from gep.models.compact_reply import CompactReply
from gep.evaluation.evaluate import predict
from gep.evaluation.reply_probe import ReplyProbe


class ReplyProbeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(43)
        self.player = CompactReply()
        # The default zero correction would hide a broken intervention.
        self.player.delta.weight = mx.ones_like(self.player.delta.weight)
        self.player.freeze()
        self.inputs = (
            mx.random.randint(0, 13, (2, 64)), mx.array([[0, 0], [7, 0]]),
            mx.array([[[0, 8], [4, 60], [1, 16]], [[1, 18], [3, 10], [7, 15]]]),
            mx.array([[True, False, True], [False, True, False]]),
        )

    def test_controls(self):
        with self.assertRaises(ValueError):
            ReplyProbe(self.player, "unknown")
        for mode, refine in (("exact", True), ("direct", False)):
            actual = ReplyProbe(self.player, mode)(*self.inputs)
            expected = self.player(*self.inputs, refine=refine)
            for a, b in zip(actual, expected):
                np.testing.assert_allclose(a, b, atol=1e-6)

    def test_mean_preserves_queries_and_averages_only_legal_summaries(self):
        player = self.player
        pieces, aux, moves, legal = self.inputs
        original, value, reply = player(*self.inputs)
        direct = player(*self.inputs, refine=False)[0]
        probe = ReplyProbe(player)
        logits, v, axes = probe(*self.inputs)
        np.testing.assert_array_equal(v, value)
        np.testing.assert_array_equal(axes, reply)
        np.testing.assert_array_equal(np.asarray(logits)[~np.asarray(legal)], -1e9)
        self.assertGreater(abs((original - logits)[0]).max().item(), 1e-5)
        self.assertAlmostEqual(original[1, 1].item(), logits[1, 1].item(), places=5)

        x = player.features(pieces, aux)
        for i, indices in enumerate(([0, 2], [1])):
            shared = []
            for axis in range(2):
                reads = [mx.softmax(reply[i, j, axis]) @ player.content(x[i]) for j in indices]
                shared.append(mx.stack(reads).mean(axis=0))
            for j in indices:
                start, end = moves[i, j].tolist()
                query = player.query(mx.concatenate([x[i, start], x[i, end]]))
                evidence = mx.concatenate([query, *shared])
                correction = player.delta(nn.silu(player.judge(evidence))).item()
                self.assertAlmostEqual(logits[i, j].item(), direct[i, j].item() + correction, places=5)
        np.testing.assert_allclose(predict(probe, self.inputs, batch=1)[0], logits, atol=1e-5)
