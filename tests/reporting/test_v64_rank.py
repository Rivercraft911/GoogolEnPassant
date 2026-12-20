from unittest import TestCase

import numpy as np

from benchmarks.reporting import v64_rank as study


class RankTest(TestCase):
    def setUp(self):
        rng = np.random.default_rng(31)
        n = 512
        s = np.full((n, 80), -1., np.float32)
        s[:, :3] = rng.uniform(size=(n, 3))
        p = np.zeros((n, 80), np.float32)
        p[:, :6] = rng.dirichlet([1.]*6, n)
        self.rows = dict(x=np.ones((n, 64), np.uint8), count=np.full(n, 6, np.uint8), score=s, teacher=p)

    def test_features_ignore_permutation_and_hidden_fields(self):
        for use in (False, True):
            before = study.features(self.rows, use)
            alt = dict(self.rows, loss1=np.zeros(512), loss5=np.zeros(512))
            for k in ("score", "teacher"):
                alt[k] = self.rows[k].copy()
                alt[k][:, :6] = self.rows[k][:, [2, 1, 4, 5, 0, 3]]
            np.testing.assert_allclose(before, study.features(alt, use), atol=1e-10)
        del self.rows["teacher"]
        self.assertEqual(study.features(self.rows, False).shape, (512, 9))

    def test_ridge_fit_constants_interactions_and_replay(self):
        x = np.random.default_rng(1).normal(size=(500, 3))
        x[:, 2] = 1.
        target = 3*x[:, 0]+x[:, 1]*x[:, 0]+.5
        fitted = study.learn(x, target)
        pred = study.estimate(x, fitted)
        self.assertLess(np.abs(target-pred).mean(), .05)
        np.testing.assert_allclose(study.estimate(x[:7], fitted), pred[:7])
        np.testing.assert_allclose(study.estimate(x, study.learn(x, np.ones(500))), 1)
        self.assertEqual(study.design(x).shape, (500, 9))
        with self.assertRaises(ValueError):
            study.learn(x, np.ones(499))

    def test_invalid_archive_and_teacher(self):
        self.rows["teacher"][0, 10] = .01
        with self.assertRaises(ValueError):
            study.features(self.rows, True)
        self.rows["score"][0] = -1.
        with self.assertRaises(ValueError):
            study.features(self.rows, False)

    def test_sampler_skips_exposure_and_rejects_repeated_families(self):
        from unittest.mock import patch
        from benchmarks.data import v64_priority as data

        families = np.arange(50)
        with (patch.object(data, "SIZE", 10),
              patch.object(data.cases, "index", return_value=np.arange(30)),
              patch.object(data.cases, "families", return_value=families)):
            rows = dict(x=None, aux=None)
            ids, count = data.sample(None, rows)
            self.assertEqual(count, 20)
            self.assertTrue(np.all(ids >= 30))
            self.assertEqual(len(np.unique(ids)), 10)
            np.testing.assert_array_equal(ids, data.sample(None, rows)[0])
            families[30:] = 31
            with self.assertRaises(ValueError):
                data.sample(None, rows)

    def test_summary_never_exports_the_model(self):
        data = dict(models=dict(a=dict(fit_s=1, model=dict(penalty=.01, coefficients=[1., 2.], intercept=.05))))
        saved = study.summary(data)
        self.assertEqual(saved["models"]["a"]["parameters"], 3)
        self.assertNotIn("coefficients", str(saved))
        self.assertIn("coefficients", str(data))
