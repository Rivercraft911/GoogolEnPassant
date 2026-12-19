import unittest
import numpy as np

from benchmarks.reporting import rev2_generalization as study


class GeneralizationTest(unittest.TestCase):
    def test_exclude_prior_or_multiple_exposure_even_across_shards(self):
        groups = {9: ["a", "b", "c", "d"], 20: ["b", "e"]}
        exposures = {"a": {9: 2}, "b": {4: 1, 9: 1}, "c": {9: 1}, "d": {9: 1}, "e": {}}
        indices, skipped = study.unique_indices(groups, exposures, 1)
        self.assertEqual(indices, {9: [2], 20: [1]})
        self.assertEqual(skipped, {"9": 2, "20": 1})
        with self.assertRaises(ValueError):
            study.unique_indices(groups, exposures, 2)

    def test_zero_probability_and_target_rounding(self):
        target = study.normalized([[.75, .25, 0], [1.0000001, 0, 0]])
        entropy = -(.75 * np.log(.75) + .25 * np.log(.25))
        result = study.divergence(np.array([entropy, np.log(2)]), target)
        np.testing.assert_allclose(result, [0., np.log(2)], atol=1e-12)
        for p in ([[.9, 0]], [[1.1, -.1]], [[np.nan]]):
            with self.assertRaises(ValueError):
                study.normalized(p)
        with self.assertRaises(ValueError):
            study.divergence(np.array([0., 1.]), target)

    def test_training_gain_sign_and_paired_replay(self):
        def records(latest, unseen):
            return {k: np.full((3, 12), v) for k, v in zip(study.PANELS, (.2, latest, unseen), strict=True)}
        original = {"5": records(.5, .6), "10": records(.3, .5)}
        results = study.summarize(dict(book=original, blunder=original, repeat={"10": records(.6, .4)}))
        for size in ("book", "blunder"):
            self.assertAlmostEqual(results[size]["unseen_gain"]["change"], .1)
            np.testing.assert_allclose(results[size]["new_minus_unseen"]["ci95"], [.1, .1])
        self.assertAlmostEqual(results["repeat_minus_fresh"]["10-11m"]["change"], -.1)
        self.assertAlmostEqual(results["repeat_minus_fresh"]["9-10m"]["change"], .3)
        with self.assertRaises(ValueError):
            study.difference(np.ones(8), np.ones(7))


if __name__ == "__main__":
    unittest.main()
