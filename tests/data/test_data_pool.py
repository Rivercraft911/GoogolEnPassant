import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.data import data_pool as pool


class PoolTests(unittest.TestCase):
    def test_views_are_overlapping_but_never_repeat_files(self):
        small, big = pool.choose(180, 701), pool.choose(200, 701)
        self.assertEqual((len(small), len(big)), (362, 402))
        self.assertTrue(set(small.values()) < set(big.values()))
        self.assertEqual(big["blind"], ("v6", "blind"))
        self.assertEqual(big["dev"], ("v6", "dev"))
        self.assertEqual(small, pool.choose(180, 701))
        self.assertNotEqual(small, pool.choose(180, 702))
        for plan in (small, big):
            for k, (v, name) in plan.items():
                if k.startswith("part"):
                    self.assertTrue(name.startswith("part"))
                    if plan is small:
                        self.assertEqual(v, "v7")
        with self.assertRaises(ValueError):
            pool.choose(181, 701)

    def test_published_links_keep_original_digest(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            src = root / "part00.npz"
            src.write_bytes(b"payload")
            files = {"v7": {"part00": (src, pool.sha(src), 500000)}}
            pool.materialize(root / "view", 180, {"part123": ("v7", "part00")}, files, {}, 701)
            path = root / "view" / "part123.npz"
            self.assertTrue(src.samefile(path))
            self.assertEqual(pool.read(path.with_suffix(".json"))["sha256"], pool.sha(src))

    def test_incomplete_or_changed_files_never_publish(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            with self.assertRaises(FileNotFoundError):
                pool.publish(root, root / "ready")
            self.assertFalse((root / "ready").exists())
            path = root / "part00.npz"
            path.write_bytes(b"good")
            marker = path.with_suffix(".json")
            marker.write_text(json.dumps(dict(file=path.name, bytes=4, rows=500000,
                                              sha256=pool.sha(path))))
            full = root / "complete.json"
            full.write_text(json.dumps({"archives": {"part00": pool.sha(marker)}}))
            (root / "verified.json").write_text(json.dumps(dict(
                all_unique=500000, train_rows=500000, replayed=500000,
                prior_overlap=0, between_split_overlap=0, blind_rows=0, dev_rows=0,
                manifests={"complete.json": pool.sha(full)})))
            self.assertEqual(len(pool.inspect(root, 1, 0)), 1)
            path.write_bytes(b"oops")
            with self.assertRaisesRegex(ValueError, "Changed archive"):
                pool.inspect(root, 1, 0)
