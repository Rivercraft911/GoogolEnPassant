from pathlib import Path
import sys
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from gep.echo import EchoModel
from gep.model import count_params

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    from echo_eight.eight import Eight
    from echo_eight.mentor import Mentor
    from echo_eight.inventory import impossible_inventory
    from echo_eight.player import Player
finally:
    sys.path.pop(0)


class EchoEightTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(1801)

    def encoded(self, width=12):
        # Unique scores make the shortlist unambiguous. Poison masked inputs.
        legal = mx.arange(width)[None, :] < mx.array([[0], [1], [5], [width]])
        z = mx.random.normal((4, 64, 96))
        moves = mx.random.randint(0, 64, (4, width, 2))
        logits = mx.where(legal, -.12 * mx.arange(width)[None, :], -1e9)
        reply = mx.random.normal((4, width, 2, 64))
        return (z, mx.where(legal[..., None], moves, 999), legal, logits,
                mx.where(legal[..., None, None], reply, float("nan")))

    def test_promotion_inventory(self):
        from gep.board import encode_fen
        # Same-color bishops require a promotion. Orientation must not change feasibility.
        examples = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r2qkbnr/bppppppp/p2n4/8/3P2P1/5N2/PPP1PP1P/RNBQKB1R w KQkq - 0 1",
            "r2qkbnr/bppppppp/p2n4/8/3P2P1/5N2/PPP1PP1P/RNBQKB1R b KQkq - 0 1",
            "r2qkbnr/bppppppp/3n4/8/3P2P1/5N2/PPP1PP1P/RNBQKB1R w KQkq - 0 1",
            "4rkr1/2prrrp1/2ppR1p1/5p2/8/2R1R1R1/2R1QQR1/2RQKQR1 w - - 0 1",
        ]
        x = np.stack([encode_fen(f)[0] for f in examples])
        np.testing.assert_array_equal(impossible_inventory(x), [False, True, True, False, True])
        np.testing.assert_array_equal(impossible_inventory(x, bishop_colors=False),
                                      [False, False, False, False, True])
        with self.assertRaises(ValueError):
            impossible_inventory(x[:, :63])

    def test_identity_masks_and_permutation(self):
        for cls, size in ((Eight, 1845), (Mentor, 3504544)):
            head = cls()
            self.assertEqual(count_params(head), size)
            enc = self.encoded()
            np.testing.assert_array_equal(head(*enc), enc[3])
            head.delta.weight = .1 * mx.random.normal(head.delta.weight.shape)
            for width in (0, 1, 3, 8, 12, 80):
                with self.subTest(head=cls.__name__, width=width):
                    z, m, legal, logits, reply = self.encoded(width)
                    pred = head(z, m, legal, logits, reply)
                    self.assertEqual(pred.shape, logits.shape)
                    if width == 0:
                        continue
                    self.assertTrue(mx.isfinite(pred).all().item())
                    self.assertTrue(mx.all(legal | (pred == -1e9)).item())
                    if cls is Eight:
                        np.testing.assert_array_equal(pred[:, 0], logits[:, 0])
                        np.testing.assert_array_equal(pred[:, 8:], logits[:, 8:])
                    order = mx.arange(width - 1, -1, -1)
                    actual = head(z, m[:, order], legal[:, order], logits[:, order], reply[:, order])
                    np.testing.assert_allclose(actual, pred[:, order], atol=3e-6)

    def test_shared_update_and_competition(self):
        enc = tuple(x[2:] for x in self.encoded())
        for cls in (Eight, Mentor):
            head = cls()
            optimizer = optim.SGD(.03)

            def loss(model):
                return nn.losses.cross_entropy(model(*enc), mx.array([1, 1])).mean()

            calculate = nn.value_and_grad(head, loss)
            for step in range(2):
                value, grads = calculate(head)
                self.assertTrue(mx.isfinite(value).item())
                # The zero readout initially blocks all other gradients.
                if step == 1:
                    for key, g in tree_flatten(grads):
                        self.assertTrue(mx.isfinite(g).all().item(), key)
                        self.assertGreater(mx.abs(g).max().item(), 0, key)
                optimizer.update(head, grads)
                mx.eval(head.parameters())
            self.assertGreater(mx.abs(head(*enc) - enc[3]).max().item(), 0)
            if cls is Eight:
                # Only perturb the second proposal. The third can see it via
                # recurrent interaction, never through its own initial features.
                reply = np.array(enc[-1]).copy()
                reply[:, 1, :, 0] = 100.
                changed = (*enc[:-1], mx.array(reply))
                np.testing.assert_array_equal(head(*enc, rounds=0)[:, 2],
                                              head(*changed, rounds=0)[:, 2])
                difference = head(*enc)[:, 2] - head(*changed)[:, 2]
                self.assertGreater(mx.abs(difference).max().item(), 1e-6)

    def test_player_inherits_echo_and_round_trips_strictly(self):
        parent = EchoModel()
        parent.eval()
        _, moves, legal, _, _ = self.encoded()
        pieces = mx.random.randint(0, 13, (4, 64))
        aux = mx.array([[7, 0], [0, 3], [4, 5], [1, 0]])
        batch = pieces, aux, moves, legal
        raw = parent(*batch)

        def same(a, b):
            for x, y in zip(a, b, strict=True):
                np.testing.assert_array_equal(x, y)

        with tempfile.TemporaryDirectory() as tmp:
            base, head, combined = (str(Path(tmp) / f"{name}.safetensors")
                                    for name in ("echo", "eight", "player"))
            parent.save_weights(base)
            p = Player.from_echo(base)
            same(p(*batch), raw)
            self.assertEqual(count_params(p), 470987)
            self.assertLess(2 * count_params(p), 942057)
            self.assertEqual(sum(x.size for _, x in tree_flatten(p.trainable_parameters())), 1845)
            readout = Eight()
            readout.delta.weight = .1 * mx.random.normal((1, 12))
            readout.save_weights(head)
            p = Player.from_echo(base, head)
            same(p(*batch, adjust=False), raw)
            same(p(*batch, refine=False), parent(*batch, refine=False))
            enc = parent.features(pieces, aux), moves, legal, raw[0], raw[2]
            expected = readout(*enc), raw[1], raw[2]
            self.assertGreater(mx.abs(expected[0] - raw[0]).max().item(), 0)
            same(p(*batch), expected)
            p.save_weights(combined)
            self.assertEqual(sum(x.size for x in mx.load(combined).values()), 470987)
            restored = Player.from_checkpoint(combined)
            same(restored(*batch), expected)
            same(restored(*batch, rounds=0), (readout(*enc, rounds=0), raw[1], raw[2]))
            with self.assertRaises(ValueError):
                Player.from_checkpoint(base)
