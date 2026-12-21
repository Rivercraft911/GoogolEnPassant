from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch
import os

from benchmarks.training import v65_book as book


def history(n):
    return [dict(step=i * book.UPDATES, positions=i * book.BLOCK, train_s=10.,
                 mean_batch_loss=[1.5, .5], dev=dict(ce=1.5), tensors_sha256=str(i))
            for i in range(1, n + 1)]


class Checkpoints(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.spec = dict(seed=book.SEED, positions=book.TARGET)
        self.rotating = self.folder / "state-1.safetensors"
        self.rotating.write_bytes(b"first")
        self.curve = history(120)
        self.doc = dict(spec=self.spec, curve=self.curve, state=self.rotating.name,
                        sha256=book.digest(self.rotating))
        self.dest = self.folder / "retained/60m"

    def test_monitor_copies_a_durable_state_once(self):
        book.save(self.folder / "progress.json", self.doc)
        monitor = book.Monitor(self.folder, Mock())
        monitor.batch(59_500_000, 500_000, 3.)
        self.assertFalse(self.dest.exists())
        monitor.batch(60_000_000, 4096, 1.)
        # Reopening at exactly this block boundary must be safe.
        book.Monitor(self.folder, Mock()).batch(60_000_000, 4096, 1.)
        self.rotating.write_bytes(b"second")
        monitor.batch(60_000_000, 8192, 2.)
        doc = book.read(self.dest / "progress.json")
        book.validate_state(self.dest, doc, self.spec, self.curve, "optimizer.safetensors")
        self.assertEqual((self.dest / doc["state"]).read_bytes(), b"first")
        self.assertEqual(monitor.live.batch.call_count, 3)
        self.curve[0]["step"] += 1
        with self.assertRaises(ValueError):
            book.validate_state(self.dest, doc, self.spec, self.curve, "optimizer.safetensors")

    def test_reject_rotated_file_or_wrong_boundary(self):
        book.save(self.folder / "progress.json", self.doc)
        self.rotating.write_bytes(b"another block")
        for mark in (45, 60, 120, 180):
            with self.subTest(mark=mark), self.assertRaises(ValueError):
                book.retain(self.folder, mark)
        self.assertFalse((self.dest / "optimizer.safetensors").exists())

    def test_cannot_substitute_another_saved_run(self):
        self.doc["spec"]["seed"] += 1
        book.save(self.folder / "progress.json", self.doc)
        with self.assertRaises(ValueError):
            book.retain(self.folder, 60)

    def test_stopped_run_does_not_acquire_gpu(self):
        (self.folder / "v65").mkdir()
        (self.folder / "v65/STOP").touch()
        with patch.object(book, "trainer_lock") as lock:
            with self.assertRaises(SystemExit):
                book.run(self.folder)
            lock.assert_not_called()
        self.assertFalse(book.output(self.folder).exists())


class LongSchedule(TestCase):
    def setUp(self):
        self.control = SimpleNamespace(row=dict(curve=history(book.OLD)))
        self.spec = dict(positions=book.TARGET, prefix_blocks=book.DECAY, steps=351720)
        self.row = dict(self.spec, curve=history(book.COUNT), dev=dict(ce=1.5))
        self.row["curve"][book.SHARED]["tensors_sha256"] = "different"

    def validate(self):
        return book.validate_history(self.row, self.spec, self.control)

    def test_exactly_135m_new_visits(self):
        timing = self.validate()
        self.assertEqual((timing["new_visits"], timing["train_s"]), (135_000_000, 2700))
        self.assertEqual((book.SHARED, book.DECAY, book.COUNT), (90, 270, 360))
        self.assertEqual(book.COUNT * book.UPDATES, 351720)

    def test_refuse_to_inherit_the_short_decay(self):
        self.row["curve"][:120] = deepcopy(self.control.row["curve"])
        with self.assertRaises(ValueError):
            self.validate()

    def test_wrong_history_or_nonfinite_loss(self):
        for i, key, value in [(89, "tensors_sha256", "changed"), (312, "step", 0), (311, "positions", 1),
                              (253, "mean_batch_loss", [float("nan"), 1.]), (99, "train_s", float("inf")),
                              (359, "dev", dict(ce=1.2))]:
            item = self.row["curve"][i]
            old = item[key]
            item[key] = value
            with self.subTest(block=i, key=key), self.assertRaises(ValueError):
                self.validate()
            item[key] = old

    @skipUnless(os.getenv("V65_WORK"), "Requires the original Book on the SSD")
    def test_exact_parent_and_extension(self):
        work = Path(os.environ["V65_WORK"]).resolve()
        control = book.parent(work)
        boundary = book.split(control)
        self.assertEqual((boundary["positions"], boundary["steps"]), (45_000_000, 87930))
        self.assertEqual(boundary["state_sha256"],
                         "0959f6ce5a27f76f341fbb440e318846d85401a91b946372adfbb62bcbd9695d")
        # Fill the unused tail with unique IDs until the real 180M manifest exists.
        cache = work / "v63/scale-cache"
        old = book.read(cache / "manifest120.json")
        tail = [dict(file=f"shard{i:03d}.npz", rows=book.BLOCK, sha256=f"{i:064x}")
                for i in range(book.OLD, book.COUNT)]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            book.save(path, dict(old, shards=old["shards"] + tail))
            spec = book.expected(control, path)
            self.assertEqual(spec["share_from"], boundary)
            self.assertEqual((spec["positions"], spec["steps"]), (180_000_000, 351720))
            prepared = {k: v for k, v in spec.items() if k not in ("share_from", "prefix_blocks", "numpy")}
            inherited = book.rev2_prefix.prepare(prepared, control.weights.parent, lambda: None)
            self.assertEqual(inherited, control.row["curve"][:90])
            self.assertEqual(prepared, spec)
            with self.assertRaises(ValueError):
                book.expected(control, cache / "manifest120.json")

    @skipUnless(os.getenv("V65_AUDITED"), "Requires the complete 180M training audit")
    def test_real_audit_and_restart_proofs(self):
        work = Path(os.environ["V65_AUDITED"]).resolve()
        control = book.parent(work)
        manifest, info = book.labels(work, lambda: None, verify_files=False)
        spec = book.expected(control, manifest)
        request = book.specification(work, control, info, lambda: None)
        self.assertEqual(spec["share_from"], request["split"])
        self.assertEqual(request["manifest"], book.digest(manifest))
        self.assertEqual(len(spec["shards"]), 360)
        self.assertEqual(info["checked"], 92160)
