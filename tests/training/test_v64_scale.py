import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.training import v64_scale as scale
from benchmarks.evaluation.rev2_matches import save, digest


class BookLocalTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "v64/scale/book-6411-10m"
        self.out.mkdir(parents=True)

    def test_only_local_budgets(self):
        direct = scale.stages(self.out.parent, 6411, 10)
        self.assertEqual(direct, (self.out, None))
        middle, src = scale.stages(self.out.parent, 6411, 30)
        self.assertEqual(src, self.out)
        self.assertEqual(scale.stages(self.out.parent, 6411, 60)[1], middle)
        for n in (0, 15, 100, 180):
            with self.assertRaises(ValueError):
                scale.stages(self.out.parent, 6411, n)

    def test_stop_file_interrupts_job_and_preparation(self):
        for p in (self.out, self.out.parent, self.root/"v64", self.root/"v63/control",
                  self.root/"v63/scale-cache", self.root/"v27/control"):
            p.mkdir(exist_ok=True, parents=True)
            scale.guard(self.root, self.out)
            flag = p/"STOP"
            flag.touch()
            with self.assertRaisesRegex(SystemExit, "Stop requested"):
                scale.guard(self.root, self.out)
            with self.assertRaisesRegex(SystemExit, "Stop requested"):
                scale.cache.run(self.root, self.root/"cache", "invalid", 1, "metal",
                                check_stop=lambda: scale.guard(self.root, self.out))
            flag.unlink()

    def test_first_block_required_after_audit(self):
        folder = self.root/"v63/scale-cache"
        folder.mkdir(parents=True)
        manifest, receipt = folder/"manifest20.json", folder/"verified20-metal.json"
        save(manifest, {})
        save(receipt, {})
        with patch.object(scale.rev2_scale_pair, "verify_inputs") as verify:
            verify.return_value = dict(shards=[dict(sha256="old")])
            with self.assertRaisesRegex(ValueError, "first block"):
                scale.prepare(self.root, 20, lambda: None)
            verify.return_value = dict(shards=[dict(sha256=scale.FIRST)])
            stop = lambda: None
            self.assertEqual(scale.prepare(self.root, 20, stop), (manifest, receipt))
            verify.assert_called_with(folder, digest(manifest), scale.INDEX, digest(receipt),
                                      "metal", stop, blocks=20)

    def test_changed_probe_fails_closed(self):
        path = self.out.parent/"restart-metal-6411.json"
        save(path, dict(code={"wrong": "version"}))
        with self.assertRaisesRegex(ValueError, "Mismatched restart"):
            scale.pilot(self.root, 6411, "metal", lambda: None)

    def test_live_batch_progress_is_separate_from_a_saved_state(self):
        reporter = scale.Progress(self.out, 10_000_000, 6411)
        reporter.phase("training")
        reporter.batch(scale.BLOCK, scale.BLOCK, 200.)
        info = scale.read(self.out/"live.json")
        self.assertEqual(info["positions"], 1_000_000)
        self.assertEqual(info["rate"], 2500.)
        self.assertFalse((self.out/"progress.json").exists())
