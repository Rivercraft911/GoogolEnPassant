import unittest

import numpy as np

from benchmarks.data.rev2_exposure import records, summarize
from benchmarks.data.rev2_openings import views


class ExposureTest(unittest.TestCase):
    def test_representatives_match_existing_orientation_rule(self):
        rng = np.random.default_rng(6601)
        x = rng.integers(0, 13, (1001, 64), dtype=np.uint8)
        # Ties at the start and end of the packed key are common in endings.
        x[:500, :24] = x[:500, -24:] = 0
        x[500] = 0
        coded = records(x, np.zeros((len(x), 2), dtype=np.uint8), 0)
        for raw, row in zip(x, coded, strict=True):
            orientations = list(views(raw.tobytes()))
            key = ((row[:32, None] >> [4, 0]) & 15).astype(np.uint8).tobytes()
            self.assertEqual(key, min(orientations))
            self.assertEqual(row[32], orientations.index(key))
            self.assertEqual(list(views(key))[row[32]], raw.tobytes())

    def test_matching_inputs_placements_and_symmetric_boards(self):
        x = np.zeros(64, dtype=np.uint8)
        x[[0, 31, 57]] = [6, 1, 12]
        a, b, c, d = [np.frombuffer(key, np.uint8) for key in views(x.tobytes())]
        both = np.zeros((2, 2), dtype=np.uint8)
        groups = [records(np.array([a, a]), both, 0),
                  records(np.array([a, b]), np.array([[1, 0], [0, 0]], dtype=np.uint8), 1),
                  records(np.array([b, c]), both, 2),
                  records(np.array([a, d]), both, 3)]
        out = summarize(np.concatenate(groups))
        self.assertEqual(out["distinct"]["original10"], dict(families=1, placements=2, inputs=3))
        self.assertEqual(out["common"]["halves"], dict(families=1, placements=1, inputs=0))
        self.assertEqual(out["common"]["original10_scale10"], dict(families=1, placements=1, inputs=1))
        self.assertEqual(out["common"]["original10_scale30"], dict(families=1, placements=2, inputs=2))

    def test_reject_non_chess_values(self):
        with self.assertRaises(ValueError):
            records(np.full((1, 64), 13, np.uint8), np.zeros((1, 2), np.uint8), 3)
        with self.assertRaises(ValueError):
            records(np.zeros((1, 64), np.uint8), np.full((1, 2), 9, np.uint8), 3)
