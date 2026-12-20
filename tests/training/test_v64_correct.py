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


class BroadCorrections(unittest.TestCase):
    def test_move_probability_even_when_target_already_changed(self):
        scores = np.array([[-1., .7, 0.], [.3, .9, -1.], [.1, .4, .8]])
        target = np.array([[.25, .65, .1], [.6, .2, .2], [.4, .3, .3]])
        teacher = np.tile([.7, .2, .1], (3, 1))
        changed = pilot.move_mass(target, teacher, scores, 2)
        np.testing.assert_allclose(changed, [[.05, .85, .1], [.12, .68, .2], [.4, .3, .3]])
        np.testing.assert_array_equal(target[0], [.25, .65, .1])
        with self.assertRaises(ValueError):
            pilot.move_mass(target, teacher, np.array([[.6, .61, .6]]*3), 2)

    def test_training_and_validation_paths_are_distinct(self):
        from pathlib import Path
        from benchmarks.data import v64_correct_broad as broad

        earlier = set((0, 1)+pilot.TRAIN+pilot.EVAL)
        self.assertTrue(earlier.isdisjoint(broad.TRAIN+broad.EVAL))
        self.assertTrue(set(broad.TRAIN).isdisjoint(broad.EVAL))
        path = pilot.model_path(Path("work"), "edited", pilot.SEEDS[0])
        alternate = pilot.model_path(Path("work"), "edited", pilot.SEEDS[0], broad=True)
        self.assertNotEqual(path, alternate)

    def test_trigger_is_missing_or_large_shared_gap(self):
        from benchmarks.data.v64_correct_broad import proposal_mask
        teacher = np.tile([.7, .3], (4, 1))
        scores = np.array([[-1., .5], [.3, .45], [.41, .45], [.55, .5]])
        np.testing.assert_array_equal(proposal_mask(scores, teacher), [True, True, False, False])


class FrozenReadout(unittest.TestCase):
    def test_placement_split_is_order_invariant(self):
        from benchmarks.data.v64_correct_readout import split

        keys = np.array([bytes([i])*32 for i in range(48)], dtype="V32")
        s = split(keys)
        self.assertTrue(s.any() and (~s).any())
        np.testing.assert_array_equal(split(keys[::-1]), s[::-1])

    def test_pairs_preserve_stratum_confidence_and_scarce_controls(self):
        from benchmarks.data.v64_correct_readout import matched

        confidence = np.array([[.5, .4, 1.], [.56, .4, 1.], [.52, .4, 1.], [.47, .4, 1.],
                               [.54, .4, 1.], [.52, .4, 2.]])
        strata = np.array([1, 1, 1, 1, 2, 1])
        pos = np.array([True, True, False, False, False, False])
        pairs = matched(confidence, strata, pos, np.ones(len(pos), bool))
        np.testing.assert_array_equal(pairs, [[0, 3], [1, 2]])
        eligibility = np.array([False, True, True, True, True, True])
        np.testing.assert_array_equal(matched(confidence, strata, pos, eligibility), [[1, 2]])

    def test_residual_learning_uses_the_pair_direction(self):
        from benchmarks.training.v64_correct_readout import fit

        x = np.array([[3., 1.], [-3., 1.], [4., 1.], [-4., 1.]])
        w = fit(x, np.array([1., 0., 1., 0.]))
        self.assertGreater(w[0], 0)
        self.assertAlmostEqual(w[1], 0)
        neutral = fit(np.ones_like(x), np.array([1., 0., 1., 0.]))
        np.testing.assert_array_equal(neutral, [0., 0.])

    def test_readout_stationarity_at_full_width(self):
        from benchmarks.training.v64_correct_readout import D, RIDGE, fit

        rng = np.random.default_rng(333)
        x = rng.normal(size=(480, D))
        y = np.arange(len(x)) % 2
        w = fit(x, y.astype(float))
        p = 1./(1.+np.exp(-(x*w).sum(1)))
        scale = np.sqrt((x*x).mean(0))
        derivative = ((p-y)[:, None]*x).mean(0)/scale + RIDGE*w*scale
        np.testing.assert_allclose(derivative, 0., atol=1e-7)

    def test_only_unrestricted_challenger_is_a_repair(self):
        from benchmarks.training.v64_correct_readout import decisions

        z = np.tile([2., 1., 0., -1e9], (4, 1))
        adj = np.array([[0., 2., 5., 0.], [0., 0., 3., 0.], [0., 2., 0., 0.], [0., 0., 0., 2e9]])
        values = decisions(z, z > -1e6, np.zeros(4, int), np.ones(4, int), adj)
        np.testing.assert_array_equal(values["repair"], [False, True])
        np.testing.assert_array_equal(values["spoil"], [True, False])
        np.testing.assert_array_equal(values["net"], [-1., 1.])
        np.testing.assert_array_equal(values["third_on_controls"], [True, False])
        np.testing.assert_array_equal(values["third_on_errors"], [True, False])

    def test_clear_net_must_beat_both_controls_and_meet_absolute_floor(self):
        from benchmarks.training.v64_correct_readout import summarize, verdict

        rows = {k: np.full(50, .25) for k in ("net", "net_vs_margin", "net_vs_shuffled", "repair")}
        rows["spoil"] = np.zeros(50)
        test = summarize(rows, True)
        self.assertTrue(verdict({"pairs": 96}, test)["advance"])
        self.assertFalse(verdict({"pairs": 95}, test)["advance"])
        test["ci95"]["net_vs_shuffled"][0] = 0.
        self.assertFalse(verdict({"pairs": 96}, test)["advance"])
