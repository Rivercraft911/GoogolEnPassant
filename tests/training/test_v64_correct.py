import unittest

import numpy as np

from benchmarks.training import v64_correct as pilot


class SelectiveCorrection(unittest.TestCase):
    def sample(self):
        inputs = np.arange(10)
        policy = np.tile(np.array([.61, .3, .09], np.float32), (10, 1))
        return dict(x=inputs[:, None], aux=inputs[:, None], m=inputs[:, None],
                    legal=policy > 0, target=policy, value=inputs.astype(np.float32) / 10,
                    teacher=policy.copy(), score=np.tile(np.array([.1, .5, -1.]), (10, 1)))

    def test_edit_is_permutation_of_target_only(self):
        data = self.sample()
        edited, same, replay = [pilot.training_data(data, arm, count=2, total=8)
                                for arm in pilot.ARMS]
        for key in pilot.FIELDS:
            np.testing.assert_array_equal(edited[key][2:], replay[key][2:])
            np.testing.assert_array_equal(edited[key][2:], same[key][2:])
            if key != "target":
                np.testing.assert_array_equal(edited[key], same[key])
        np.testing.assert_array_equal(edited["target"][:2], same["target"][:2, [1, 0, 2]])
        np.testing.assert_array_equal(np.sort(edited["target"]), np.sort(same["target"]))
        np.testing.assert_array_equal(replay["x"].ravel(), [8, 9, 2, 3, 4, 5, 6, 7])
        np.testing.assert_array_equal(same["x"].ravel(), np.arange(8))

    def test_reject_missing_or_indistinct_grades(self):
        for first in [-1., .41, .5, .7]:
            data = self.sample()
            data["score"][0, 0] = first
            with self.assertRaises(ValueError):
                pilot.training_data(data, "edited", count=2, total=8)

    def test_reject_when_ordinary_blend_has_already_corrected_l1(self):
        data = self.sample()
        data["target"][0] = [.2, .7, .1]
        with self.assertRaises(ValueError):
            pilot.training_data(data, "edited", count=2, total=8)

    def test_training_and_development_shards_are_distinct(self):
        self.assertFalse(set(pilot.TRAIN).intersection(pilot.EVAL))
        self.assertFalse(set((0, 1)).intersection(pilot.TRAIN + pilot.EVAL))
