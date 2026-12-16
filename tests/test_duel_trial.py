from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

import mlx.core as mx
import numpy as np

from gep.duel import Duel, PairMargin
from gep.echo_workspace import EchoWorkspace
from gep.play import load_player

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    from duel_trial import pair_loss, train_comparators
finally:
    sys.path.pop(0)


class MarginTrainingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(701)

    def test_mass_scaling_and_swapped_candidates(self):
        head = PairMargin()
        head.score = mx.random.normal((256,)) * .03
        data = mx.random.normal((4, 2, 256))
        gap = mx.array([.1, 0., .2, 1.])
        w = mx.array([[.25, .15], [.5, .5], [.4, 0.], [0., .1]])
        loss = pair_loss(head, data, gap, w)
        self.assertGreater(loss.item(), 0.)
        self.assertAlmostEqual(loss.item(), pair_loss(head, data[:, ::-1], -gap, w[:, ::-1]).item())
        self.assertAlmostEqual(loss.item() / 2, pair_loss(head, data, gap, w / 2).item())
        self.assertEqual(pair_loss(head, data, gap, mx.zeros_like(w)).item(), 0.)

    def test_matching_frozen_inputs_and_correct_inference_route(self):
        net = EchoWorkspace()
        x = mx.random.randint(0, 13, (4, 64))
        aux = mx.zeros((4, 2), mx.int32)
        moves = mx.random.randint(0, 64, (4, 6, 2))
        legal = mx.ones((4, 6), mx.bool_)
        labels = mx.softmax(mx.random.normal((4, 6)), axis=1)
        inputs = [x, aux, moves, legal]
        with tempfile.TemporaryDirectory() as d, redirect_stdout(StringIO()):
            paths = []
            for encoded in (False, True):
                dest = Path(d) / str(encoded)
                paths.append(dest)
                (dest / "distill").mkdir(parents=True)
                net.save_weights(str(dest / "distill/model.safetensors"))
                data = [net.features(x, aux), aux, moves, legal] if encoded else inputs
                train_comparators(dest, data, labels, batch=2, compiled=False, encoded=encoded)
            for arm, name in (("latent", "duel"), ("flat", "duel-flat")):
                results = [json.loads((p / arm / "result.json").read_text()) for p in paths]
                self.assertEqual(results[0]["trainable"], 512)
                self.assertEqual(results[0]["parameters"], 471006)
                models = [load_player(p / arm / "model.safetensors", arch=name) for p in paths]
                np.testing.assert_allclose(models[0].duel.score, models[1].duel.score, atol=1e-7)
                check = Duel()
                check.load_weights(str(paths[0] / arm / "model.safetensors"), strict=True)
                expected = check(*inputs, latent=arm == "latent")[0]
                np.testing.assert_array_equal(expected, models[0](*inputs)[0])
