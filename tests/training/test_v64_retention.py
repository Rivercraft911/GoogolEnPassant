"""Ensure the replay intervention leaves all 512 original targets in place."""
from unittest import TestCase

import numpy as np

from benchmarks.training import v64_retention as study


class RetentionBatch(TestCase):
    def setUp(self):
        self.order = study.replay.order(512, 7)
        self.archive = dict(x=np.arange(3584), finish=np.zeros(3584, bool))
        self.queen = dict(x=np.arange(3584, 4096), finish=np.ones(512, bool))
        self.moves = dict(x=np.arange(4096, 4352), finish=np.ones(256, bool))

    def test_every_batch_preserves_original_order(self):
        combined = study.mix(self.archive, self.queen, self.moves, self.order)
        before = self.order.reshape(-1, 32)
        after = combined["x"][before]
        self.assertEqual(len(np.unique(after)), 4096)
        self.assertTrue(np.array_equal(after[:, [0, 16]].ravel(), self.moves["x"]))
        self.assertTrue(np.array_equal(after[before >= 3584], before[before >= 3584]))
        mask = np.ones(32, bool)
        mask[[0, 16]] = False
        self.assertTrue(np.array_equal(after[:, mask], before[:, mask]))
        self.assertFalse(self.archive["finish"].any())
        self.assertTrue((combined["finish"][before].sum(1) == 6).all())

    def test_reject_wrong_slots_counts_or_missing_moves(self):
        for order in (np.roll(self.order, 1), np.zeros_like(self.order), self.order[1:]):
            with self.assertRaises(ValueError):
                study.mix(self.archive, self.queen, self.moves, order)
        self.moves["finish"][0] = False
        with self.assertRaises(ValueError):
            study.mix(self.archive, self.queen, self.moves, self.order)
