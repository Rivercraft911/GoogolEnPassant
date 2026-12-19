import unittest

import numpy as np

from benchmarks.reporting import rev2_scale_overlap as study


class ScaleOverlapTest(unittest.TestCase):
    def test_duplicate_cases_keep_the_first_selected_row_in_any_orientation(self):
        x = np.zeros((3, 64), dtype=np.uint8)
        x[0, 5] = 1
        x[1, 7] = 3
        x[2] = x[0]
        keys = study.lookup({"a": x, "b": x[:1]})
        for view in study.views(x[0].tobytes()):
            first = {"a": np.zeros(3, np.int64), "b": np.zeros(1, np.int64)}
            board = np.frombuffer(view, np.uint8).reshape(1, 64)
            study.scan(keys, board, 4, first)
            study.scan(keys, x[:1], 12, first)
            np.testing.assert_equal(first["a"], [5, 0, 5])
            np.testing.assert_equal(first["b"], [5])
        with self.assertRaises(ValueError):
            study.scan(keys, x[:, ::-1], 0, first)

    def test_scale_panel_covers_the_entire_selection(self):
        audit = study.read(study.RESULTS / "v63-endpoint-overlap.json")
        panel = study.read(study.RESULTS / "v63-endpoint-v59.json")
        self.assertEqual(audit["selection"], study.digest(study.RESULTS / "v63-scale-pool.json"))
        self.assertEqual(audit["sample"], study.read(study.RESULTS / "v63-size-generalization.json")["ids"])
        self.assertEqual(audit["placements"], 180_000_000)
        self.assertEqual(audit["development"], panel["development"])
        self.assertEqual(audit["panels"]["v59"]["boards"], panel["boards"])
        self.assertIsNone(audit["panels"]["v59"]["first"])
        self.assertEqual(audit["panels"]["v59"]["by_million"], {str(m): 0 for m in study.MARKS})
        self.assertGreater(audit["panels"][study.PANEL]["by_million"]["180"], 0)
