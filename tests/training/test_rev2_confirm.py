import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.training.rev2_confirm import checkpoint, digest, order, trainer_lock


class ConfirmationScheduleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_interleaves_matched_pairs(self):
        spec = dict(seeds=dict(blunder=[1, 2, 3], book=[4, 5, 6]),
                    candidate=dict(variant="memory", blend=.8, method="raw"))
        rows = list(order(spec, ["blunder", "book"]))
        self.assertEqual([s for _, s, _ in rows], [1, 4, 2, 5, 3, 6])
        for i, (size, _, arms) in enumerate(rows):
            self.assertEqual(size, ("blunder", "book")[i % 2])
            self.assertEqual(list(arms)[0], "candidate" if 2 <= i < 4 else "archive")
            self.assertEqual(arms["archive"], dict(variant="echo", blend=0., method="raw"))
            self.assertEqual(arms["candidate"], spec["candidate"])

    def test_wait_for_final_checkpoint_and_check_digest(self):
        path = self.root / "model.safetensors"
        path.write_bytes(b"model")
        marker = path.with_suffix(".json")
        record = dict(weights_sha256=digest(path))
        with self.assertRaises(FileNotFoundError):
            checkpoint(path, False, lambda: None)
        with patch("time.sleep", side_effect=lambda _: marker.write_text(json.dumps(record))):
            self.assertEqual(checkpoint(path, True, lambda: None), record)
        path.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            checkpoint(path, True, lambda: None)

    def test_exclusive_training(self):
        with trainer_lock(self.root):
            with self.assertRaises(BlockingIOError), trainer_lock(self.root):
                self.fail("Second trainer acquired the lock")
        with trainer_lock(self.root):
            self.assertTrue((self.root / "v27/control/gpu.lock").exists())
