from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.data import rev2_scale_cache as scale


class CompressedTrainingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder/"shard000.npz"
        self.data = dict(x=np.arange(192, dtype=np.uint8).reshape(3, 64),
                         aux=np.zeros((3, 2), dtype=np.uint8),
                         m=np.zeros((3, 3, 2), dtype=np.uint8),
                         count=np.array([2, 3, 2], np.uint8),
                         score=np.array([[.3, .2, -1], [.2, -1, .9], [.5, -1, -1]], np.float32))
        self.probs = np.array([[1., 0., 0.], [.1, .4, .5], [.5, .5, 0.]], np.float32)
        self.calls = 0

    def generate(self, rows):
        self.calls += 1
        return self.probs

    def test_dev_export_excludes_private_fields_and_checks_for_drift(self):
        root = self.folder / "v59/panel"
        root.mkdir(parents=True)
        original = root / "dev.npz"
        np.savez(original, **self.data, source_row=np.arange(3), fen=np.array(["never export"]))
        expected = self.folder / "expected.npz"
        np.savez(expected, **{k: self.data[k] for k in scale.DEV_FIELDS})
        with (patch.dict(scale.PROTECTED, {"v59/panel/dev.npz": scale.digest(original)}),
              patch.object(scale, "TRAIN_DEV", scale.digest(expected))):
            self.assertEqual(scale.development(self.folder, self.folder), scale.digest(expected))
            self.assertEqual(scale.development(self.folder, self.folder), scale.digest(expected))
            (self.folder/"dev.npz").write_bytes(original.read_bytes())
            with self.assertRaisesRegex(ValueError, "digest"):
                scale.development(self.folder, self.folder)

    def build(self, request="original", guard=lambda: None):
        with patch.object(scale, "BLOCK", 3):
            return scale.build_block(self.folder, 0, request, lambda _: self.data, self.generate, guard)

    def test_standard_reader_and_deterministic_bytes(self):
        entry = self.build()
        self.assertEqual(entry["legal"], 7)
        self.assertEqual(entry["sha256"], scale.digest(self.path))
        with np.load(self.path, allow_pickle=False) as f:
            for key, value in dict(**self.data, teacher=self.probs).items():
                np.testing.assert_array_equal(f[key], value, strict=True)
        second = self.folder/"test.npz"
        scale.write_block(second, dict(**self.data, teacher=self.probs))
        self.assertEqual(scale.digest(second), entry["sha256"])
        with self.assertRaises(FileExistsError):
            scale.write_block(second, dict(**self.data, teacher=self.probs))

    def test_resume_and_recover_publish_window_without_relabeling(self):
        entry = self.build()
        self.assertEqual(entry, self.build())
        self.path.rename(self.path.with_suffix(".pending"))
        self.assertEqual(entry, self.build())
        self.assertTrue(self.path.exists())
        self.assertEqual(self.calls, 1)

    def test_changed_plan_or_shard_is_rejected(self):
        self.build()
        with self.assertRaisesRegex(ValueError, "selection"):
            self.build(request="replacement")
        raw = self.path.read_bytes()
        self.path.write_bytes(raw[1:]+raw[:1])
        with self.assertRaisesRegex(ValueError, "digest"):
            self.build()

    def test_teacher_cannot_put_mass_on_padding(self):
        self.probs[0] = [0., 0., 1.]
        with self.assertRaisesRegex(ValueError, "policy"):
            self.build()
        self.assertFalse(self.path.exists())

    def test_guard_protects_output(self):
        def stop():
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            self.build(guard=stop)
        self.assertEqual(self.calls, 0)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_unowned_output_is_never_replaced(self):
        self.path.write_bytes(b"prior")
        with self.assertRaisesRegex(ValueError, "no receipt"):
            self.build()
        self.assertEqual(self.path.read_bytes(), b"prior")
        self.path.unlink()
        elsewhere = self.folder/"priority"
        elsewhere.write_bytes(b"data")
        self.path.with_suffix(".pending").symlink_to(elsewhere)
        with self.assertRaisesRegex(ValueError, "link"):
            self.build()
        self.assertEqual(elsewhere.read_bytes(), b"data")

    def test_prefix_extension_and_pinned_audit(self):
        # Exercise the real manifest, publication, restart and verification path.
        # Replace the 500K source and neural network with small deterministic inputs.
        def sample(i):
            return dict(self.data, x=self.data["x"] + i)

        def audit(path, expected, sha, generate):
            with np.load(scale.check(path, sha)) as archive:
                np.testing.assert_array_equal(archive["x"], expected["x"])
            return {"max_error": 0.}

        weights = self.folder/"v23/kilroy/weights.safetensors"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"fixture")
        out = self.folder/"cache"
        with (patch.object(scale, "development", return_value=scale.TRAIN_DEV),
              patch.object(scale, "BLOCK", 3), patch.object(scale, "L1", scale.digest(weights)),
              patch.object(scale, "Selection") as selection, patch.object(scale, "audit", side_effect=audit),
              patch.object(scale, "l1_long"), patch("benchmarks.data.teacher_cache.compiled_teacher"),
              patch("benchmarks.data.teacher_cache.legal_targets", return_value=self.probs) as label):
            selection.return_value.load.side_effect = sample
            scale.run(self.folder, out, "index", 1, "cpu")
            prefix = scale.digest(out/"manifest1.json")
            scale.run(self.folder, out, "index", 2, "cpu")
            self.assertEqual(scale.digest(out/"manifest1.json"), prefix)
            self.assertEqual(label.call_count, 2)
            with self.assertRaisesRegex(ValueError, "digest"):
                scale.run(self.folder, out, "index", 2, "cpu", verify=prefix)
            scale.run(self.folder, out, "index", 1, "cpu", verify=prefix)
            self.assertEqual(scale.read(out/"verified1-cpu.json")["manifest"], prefix)
            with self.assertRaisesRegex(ValueError, "Different existing"):
                scale.run(self.folder, out, "another index", 2, "cpu")
            (out/"STOP").touch()
            with self.assertRaises(SystemExit):
                scale.run(self.folder, out, "index", 2, "cpu")
