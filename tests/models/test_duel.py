from pathlib import Path
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from gep.models.duel import Duel
from gep.models.echo_workspace import EchoWorkspace
from gep.models.backbone import count_params


class DuelTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(701)
        self.net = Duel()
        self.x = mx.random.randint(0, 13, (3, 64))
        self.aux = mx.array([[0, 0], [3, 2], [2, 0]])
        self.legal = mx.arange(9)[None] < mx.array([[9], [5], [1]])
        self.moves = mx.where(self.legal[:, :, None], mx.random.randint(0, 64, (3, 9, 2)), 999)
        self.batch = self.x, self.aux, self.moves, self.legal

    def test_original_checkpoint_and_closed_margin(self):
        self.assertEqual(count_params(self.net), 471006)
        self.assertLess(2 * count_params(self.net), 942057)
        self.assertEqual(count_params(self.net.duel), 512)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "base.safetensors"
            base = EchoWorkspace()
            base.save_weights(str(path))
            player = Duel.from_workspace(path)
            for got, old in zip(player(*self.batch), base(*self.batch), strict=True):
                np.testing.assert_array_equal(got, old)
            player.duel.score = mx.full((256,), .02)
            out = Path(folder) / "duel.safetensors"
            player.save_weights(str(out))
            self.net.load_weights(str(out), strict=True)
            np.testing.assert_array_equal(player(*self.batch)[0], self.net(*self.batch)[0])
            with self.assertRaises(ValueError):
                Duel.from_workspace(out)

    def test_pair_swap_and_cached_parity(self):
        net = self.net
        net.duel.score = mx.random.normal((256,)) * .01
        logits, value, axes = net(*self.batch, compare=False)
        idx = mx.argsort(-logits, axis=1)[:, :2].astype(mx.int32)
        z = net.features(self.x, self.aux)
        for latent in (True, False):
            features = net.pair_features(z, self.moves, self.legal, idx, latent=latent)
            swapped = net.pair_features(z, self.moves, self.legal, idx[:, ::-1], latent=latent)
            self.assertEqual(features.shape, (3, 2, 256))
            np.testing.assert_allclose(swapped, features[:, ::-1], atol=1e-6)
            d = net.duel(features)
            np.testing.assert_allclose(net.duel(swapped), -d, atol=1e-6)
            self.assertGreater(mx.abs(d[:2]).max().item(), 1e-5)
            changed, v, r = net(*self.batch, latent=latent)
            np.testing.assert_allclose(changed, net.adjust(logits, self.legal, idx, d), atol=1e-6)
            np.testing.assert_array_equal(value, v)
            np.testing.assert_array_equal(axes, r)
            np.testing.assert_array_equal(logits[2], changed[2])

    def test_adjust_selected_logits_only(self):
        logits = mx.array([[4., 2., 1., -1e9], [5., 0., -1e9, -1e9], [3., -1e9, -1e9, -1e9]])
        legal = logits > -1e9
        pair = mx.array([[0, 1], [0, 0], [0, 2]])
        change = mx.array([-4., 8., 10.])
        updated = Duel.adjust(logits, legal, pair, change)
        np.testing.assert_array_equal(updated[0], [2., 4., 1., -1e9])
        np.testing.assert_array_equal(updated[1:], logits[1:])
        np.testing.assert_array_equal(updated, Duel.adjust(logits, legal, pair[:, ::-1], -change))
        single = self.x, self.aux, self.moves[:, :1], self.legal[:, :1]
        np.testing.assert_array_equal(self.net(*single)[0], self.net(*single, compare=False)[0])

    def test_cross_candidate_exchange_and_gradients(self):
        z = self.net.features(self.x, self.aux)
        pair = mx.array([[0, 1], [0, 1], [0, 1]])
        other = mx.array([[0, 2], [0, 2], [0, 1]])

        def features(indices, latent):
            return self.net.pair_features(z, self.moves, self.legal, indices, latent=latent)

        np.testing.assert_array_equal(features(pair, False)[:, 0], features(other, False)[:, 0])
        f = features(pair, True)
        self.assertGreater(mx.abs(f[:, 0] - features(other, True)[:, 0]).max().item(), 1e-6)
        head = self.net.duel
        gradient = nn.value_and_grad(head, lambda module: mx.logaddexp(-module(f[:2]), 0.).mean())
        _, grad = gradient(head)
        self.assertGreater(mx.abs(grad["score"]).max().item(), 0.)
        head.score = -.01 * grad["score"]
        _, grad = gradient(head)
        for key in ("score", "gate"):
            self.assertTrue(mx.isfinite(grad[key]).all().item())
            self.assertGreater(mx.abs(grad[key]).max().item(), 0.)
