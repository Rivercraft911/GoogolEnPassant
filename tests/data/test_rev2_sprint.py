import gzip
from pathlib import Path
import tempfile
import unittest

from benchmarks.data.rev2_bundle import pack, prepare
from benchmarks.data.rev2_families import divide as families, named
from benchmarks.data.rev2_sprint import divide, keys
from benchmarks.evaluation.rev2_matches import digest
from tests.data.test_rev2_suites import QUEENS, SPANISH, line, row


class SprintDataTests(unittest.TestCase):
    def test_disjoint_early_prefixes_and_controlled_counts(self):
        records = [
            ("balanced", line(SPANISH)),
            ("realistic", line("1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6 5. d4 exd4")),
            ("balanced", line(QUEENS)),
            ("realistic", line("1. d4 d5 2. c4 e6 3. Nf3 Nf6 4. g3 Be7 5. Bg2 O-O")),
            ("chaotic", line("1. b4 h6 2. c4 e5 3. h4 Ne7 4. Nh3 b6")),
            ("chaotic", line("1. g4 h6 2. h3 b6 3. e3 a5 4. Ba6 Bxa6")),
        ]
        counts = dict(balanced=1, realistic=1, chaotic=1)
        result = families(records, counts=counts, cap=2)
        a, b = [{keys(l)[0] for _, l in group} for group in result.values()]
        self.assertFalse(a & b)
        for group in result.values():
            self.assertCountEqual(counts, [c for c, _ in group])
        self.assertEqual(families(records, counts=counts, cap=2), result)
        with self.assertRaisesRegex(ValueError, "repeated"):
            families(records + records[:1], counts=counts, cap=2)
        with self.assertRaisesRegex(ValueError, "assignment"):
            families(records, counts=counts, cap=1)

    def test_sparse_balanced_slot_does_not_displace_required_realistic_one(self):
        rows = [dict(balanced=["a"], realistic=["b"]), dict(balanced=["c"], realistic=[])]
        self.assertEqual(named(rows, counts=dict(balanced=1, realistic=1), cap=1),
                         [("balanced", "c"), ("realistic", "b")])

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
