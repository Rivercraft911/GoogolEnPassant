from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.data.rev2_openings import views
from benchmarks.data.rev2_supply import describe, profile, scan, survivors
from benchmarks.evaluation.rev2_matches import digest


class SupplyTests(unittest.TestCase):
    def test_keep_mask_placement_shields_and_trailing_empty_squares(self):
        x = np.zeros((7, 64), dtype=np.uint8)
        x[0, [1, 5, 56]] = [6, 4, 12]
        held = set(views(x[0].tobytes()))
        for row, key in zip(x[:4], held, strict=True):
            row[:] = np.frombuffer(key, dtype=np.uint8)
        x[4:] = x[0]
        x[4:, 40] = 3
        keep = np.array([1, 1, 1, 1, 0, 1, 1], dtype=bool)
        np.testing.assert_array_equal(survivors(x, keep, held), [0, 0, 0, 0, 0, 1, 1])

    def test_exact_ties_missing_labels_and_material_boundaries(self):
        x = np.zeros((9, 64), dtype=np.uint8)
        for row, n in zip(x, [2, 7, 8, 12, 13, 24, 25, 32, 6], strict=True):
            row[:n] = 1
        count = np.full(9, 4, dtype=np.uint8)
        scores = np.full((9, 80), -1, dtype=np.float32)
        scores[:, 2] = 0
        scores[1::2, 0] = 0
        scores[3, 1] = 1
        scores[4, 3] = 0.2
        keep = np.arange(9) < 8
        result = describe(profile(x, count, scores, keep))
        self.assertEqual(result["total"], dict(rows=8, legal=32, scored=14, multiple=5, different=2))
        self.assertEqual([r["rows"] for r in result["by_pieces"].values()], [2, 2, 2, 2])
        self.assertEqual([r["different"] for r in result["by_pieces"].values()], [0, 1, 1, 0])
        self.assertEqual(describe(profile(x, count, scores, np.zeros(9, bool)))["total"]["rows"], 0)

    @patch("benchmarks.data.rev2_supply.BLOCK", 8)
    def test_fitted_rows_count_as_trained_and_candidates_are_refiltered(self):
        x = np.zeros((8, 64), dtype=np.uint8)
        x[:, :2] = 1
        x[:2, 7] = 2
        held = {x[0].tobytes()}
        groups = {"a": held, "b": held}
        values = np.full((8, 80), -1, dtype=np.float32)
        values[:, 0] = 1
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "part.npz"
            np.savez(path, x=x, score=values, count=np.full(8, 2))
            part = dict(rows=8, file=path.name, sha256=digest(path))
            used = scan(path.parent, [part], held, groups)
            self.assertEqual((used["total"]["rows"], used["overlaps"], used["excluded"]), (8, 2, 0))
            pool = scan(path.parent, [part], held, groups, np.array([[0b01111110]], np.uint8))
            self.assertEqual((pool["before"], pool["total"]["rows"], pool["excluded"]), (6, 5, 1))
            self.assertEqual(pool["by_set"], {"a": 1, "b": 1})
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                scan(path.parent, [part], held, groups)

    def test_no_legal_label_or_invalid_support(self):
        x = np.ones((1, 64), dtype=np.uint8)
        x[:, 3:] = 0
        for slot, score in [(2, 1), (1, -1), (1, -0.1), (1, 1.1), (1, np.nan)]:
            with self.subTest(slot=slot, score=score):
                values = np.full((1, 80), -1, dtype=np.float32)
                values[0, slot] = score
                with self.assertRaises(ValueError):
                    profile(x, np.array([2]), values, np.ones(1, bool))
