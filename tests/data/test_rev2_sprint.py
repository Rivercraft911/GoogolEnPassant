import gzip
from pathlib import Path
import tempfile
import unittest

from benchmarks.data.rev2_bundle import pack, prepare
from benchmarks.data.rev2_sprint import divide, keys
from benchmarks.evaluation.rev2_matches import digest
from tests.data.test_rev2_suites import QUEENS, SPANISH, row


class SprintDataTests(unittest.TestCase):
    def test_separate_opening_branches(self):
        a = row(SPANISH, 8, 10)
        b = row(QUEENS, -10, -17)
        c = row(SPANISH + " 6. Re1", 0, 5)
        d = row("1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6", -10, 20)
        rows = [a, b, c, d]
        picks = divide(rows, [a], {"balanced": 1})
        self.assertCountEqual([group[0][1] for group in picks.values()], [b, d])
        self.assertEqual(picks, divide(rows, [a], {"balanced": 1}))
        with self.assertRaisesRegex(ValueError, "Too few"):
            divide(rows, [a], {"balanced": 1}, exclude=[keys(b["line"])[1]])
        with self.assertRaisesRegex(ValueError, "Too few"):
            divide([a, c], [], {"balanced": 1})

    def test_lossless_transport_and_changed_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            original = folder / "shard00.npz"
            original.write_bytes(b"training" * 300)
            sha = digest(original)
            compressed = pack(original, folder, sha)
            self.assertEqual(gzip.decompress(compressed.read_bytes()), original.read_bytes())
            self.assertEqual(pack(original, folder, sha), compressed)
            compressed.write_bytes(gzip.compress(b"wrong"))
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                pack(original, folder, sha)
            with self.assertRaisesRegex(ValueError, "two, ten or twenty"):
                prepare(folder, 21)
