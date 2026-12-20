from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from benchmarks.training import v64_series_log as log


class StreamTest(TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory()))
        self.source, self.dest = log.storage(self.work, 6411, 30)
        self.source.mkdir(parents=True)
        request = dict(device="metal", selection=log.scale.INDEX, positions=30_000_000, seed=6411)
        log.save(self.source/"request.json", request)

    def write(self, b):
        spec = dict(size="book", seed=6411, positions=30_000_000, precision="bf16", steps=58_620,
                    shards=[{}]*60, variant="echo", blend=.8, params=982214, passes=2,
                    batch=512, optimizer="muon", warmup=256, prefix_blocks=45)
        path = self.source/f"state-{(b-1)%2}.safetensors"
        path.write_bytes(f"state{b}".encode())
        doc = dict(spec=spec, state=path.name, sha256=log.digest(path),
                   curve=[dict(step=i*977, positions=i*500_000) for i in range(1, b+1)])
        (self.source/"progress.json").unlink(missing_ok=True)
        log.save(self.source/"progress.json", doc)
        return path

    def test_complete_log_and_exact_copy(self):
        state = self.write(16)
        output = StringIO()
        stream = ["Verified 0 95069017 114.0\n", "book-6411-30m 8000000 15632 2775 boards/s {}\n",
                  "Completed book-6411-30m\n"]
        with redirect_stdout(output):
            self.assertTrue(log.record(self.work, 6411, 30, stream))
        self.assertTrue(all(row in output.getvalue() for row in stream))
        self.assertIn("Retained", output.getvalue())
        state.write_bytes(b"next update")
        copy, _ = log.archive(self.work, 6411, 30, 16)
        self.assertEqual(copy.read_bytes(), b"state16")
        copy.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "Invalid saved state"):
            log.archive(self.work, 6411, 30, 16)

    def test_drain_after_failure(self):
        self.write(16).write_bytes(b"rotated")
        loglines = ["book-6411-30m 8000000 15632 2999 boards/s {}\n",
                    "book-6411-30m 8000001 15632 2999 boards/s {}\n", "end\n"]
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertFalse(log.record(self.work, 6411, 30, loglines))
        self.assertIn("Rotated training state", err.getvalue())
        self.assertIn("Malformed training event", err.getvalue())
        self.assertEqual(out.getvalue(), "".join(loglines))
        self.assertFalse(any(self.dest.iterdir()))

    def test_fork_and_copy_share_the_same_source(self):
        self.write(30)
        with redirect_stdout(StringIO()):
            self.assertTrue(log.record(self.work, 6411, 30, ["book-6411-30m 15000000 29310 2888 boards/s {}"]))
            receipt = log.forks.capture(self.work, 6411, 20)
            _, row = log.archive(self.work, 6411, 30, 30)
        self.assertEqual(log.read(receipt)["progress"], row["progress"])

    def test_donor_windows(self):
        self.assertEqual(log.blocks(30), set(range(16, 21)) | set(range(30, 41)))
        self.assertEqual(log.blocks(60), set(range(46, 81)))
        for name in ("book-6411-60m", "book-6412-30m"):
            self.assertIsNone(log.event(f"{name} 8000000 15632 2775 boards/s", self.source))
        with self.assertRaisesRegex(ValueError, "Malformed"):
            log.event("book-6411-30m 8000000 15631 2775 boards/s", self.source)

    def test_stop_never_alters_training(self):
        self.write(16)
        self.dest.mkdir(parents=True)
        (self.dest/"STOP").touch()
        with self.assertRaises(SystemExit):
            log.archive(self.work, 6411, 30, 16)
        self.assertFalse((self.source/"STOP").exists())
