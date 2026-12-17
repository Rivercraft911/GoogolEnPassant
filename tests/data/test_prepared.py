from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import numpy as np

from gep.data import prepared
from gep.training import core as training, scale
from gep.data.prepare import build


class PreparedTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        root = Path(self.enterContext(TemporaryDirectory()))
        self.path = root / "part00.npz"
        self.cache, self.pins = root / "derived", root / "pins"
        board = chess.Board()
        positions = [board.fen()]
        for move in ("e2e4", "e7e5", "g1f3", "b8c6"):
            board.push_uci(move)
            positions.append(board.fen())
        self.rows, _ = build(positions, supervised=False)
        scores = np.full((len(positions), 80), -1., np.float32)
        scores[:, 0] = .9
        scores[1, 3] = .9
        scores[2, 1:8] = np.linspace(.1, 1., 7)
        scores[3, self.rows["count"][3] - 1] = 0.
        self.rows["score"] = scores
        np.savez(self.path, **self.rows)
        self.sha = training.digest(self.path)

    def load(self, **kwargs):
        return prepared.load_prepared(self.path, self.sha, self.cache, self.pins, **kwargs)

    def test_exact_roundtrip_and_reuse(self):
        original = training.labeled(self.path)
        cold = self.load(verified=True)
        with patch("gep.training.core.labeled", side_effect=AssertionError("cache miss")):
            hot = self.load()
        for triplet in zip(original, cold, hot, strict=True):
            expected, *actual = triplet
            for t in actual:
                self.assertEqual(expected.dtype, t.dtype)
                self.assertEqual(t.shape, expected.shape)
                self.assertEqual(np.asarray(t).tobytes(), np.asarray(expected).tobytes())
                idx = mx.array([4, 1, 2, 0])
                np.testing.assert_array_equal(t[idx], expected[idx])

    def test_source_changes_and_version_invalidate(self):
        self.load()
        self.rows["score"][0, 0] = .6
        np.savez(self.path, **self.rows)
        with self.assertRaisesRegex(ValueError, "Source archive"):
            self.load()
        self.sha = training.digest(self.path)
        self.assertAlmostEqual(float(self.load()[5][0].item()), .6)
        with patch.object(prepared, "FORMAT_VERSION", 999):
            self.load()
        self.assertEqual(len(list(self.cache.glob("*.npz"))), 3)
        self.assertEqual(len(list(self.pins.glob("*.sha256"))), 3)

    @patch("builtins.print")
    def test_training_reuses_cache_with_the_same_optimizer_updates(self, _print):
        root = self.path.parent
        training.save_json(self.path.with_suffix(".json"), dict(sha256=self.sha, rows=5))
        args = SimpleNamespace(data=root, arms=["echo-single"], seed=702, rows=5, batch=2,
                               shards=2, through_shard=1, optimizer="muon", precision="fp32",
                               warmup=2, no_eval=True, wait=0, puzzles=None, reference=None)
        runs = []
        for label in ("plain", "cold", "warm"):
            args.out = root / label
            args.out.mkdir()
            if label != "plain":
                args.prepared_cache = self.cache, self.pins
            if label == "warm":
                self.enterContext(patch("gep.training.core.labeled", side_effect=AssertionError("miss")))
                self.enterContext(patch("gep.training.scale.labeled", side_effect=AssertionError("bypass")))
            scale.train(args)
            runs.append(mx.load(str(args.out / "echo-single" / "resume-5.safetensors")))
        for actual in runs[1:]:
            self.assertEqual(runs[0].keys(), actual.keys())
            for key in actual:
                np.testing.assert_array_equal(runs[0][key], actual[key], err_msg=key)
        self.path.write_bytes(b"modified")
        args.out = root / "changed"
        args.out.mkdir()
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            scale.train(args)

    def test_pin_is_independent_of_payload(self):
        self.load()
        path, = self.cache.glob("*.npz")
        pin, = self.pins.glob("*.sha256")
        path.write_bytes(b"bad payload")
        path.with_suffix(".sha256").write_text(training.digest(path))
        with self.assertRaisesRegex(ValueError, "cache digest"):
            self.load()
        pin.unlink()
        with patch("gep.training.core.labeled", wraps=training.labeled) as validate:
            self.load()
            validate.assert_called_once_with(self.path)
        self.assertEqual(pin.read_text().strip(), training.digest(path))
        pin.write_text("0" * 64)
        with self.assertRaisesRegex(ValueError, "cache digest"):
            self.load()
        with self.assertRaisesRegex(ValueError, "outside"):
            prepared.load_prepared(self.path, self.sha, self.cache, self.cache / "pins")

    def test_failed_build_leaves_nothing_reusable(self):
        with patch("gep.data.prepared.np.savez", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                self.load()
        self.assertFalse(list(self.cache.iterdir()))
        self.assertFalse(list(self.pins.iterdir()))
        self.rows["score"][0, -1] = .75
        np.savez(self.path, **self.rows)
        self.sha = training.digest(self.path)
        with self.assertRaisesRegex(ValueError, "Invalid probability"):
            self.load()
        self.assertFalse(list(self.pins.iterdir()))
