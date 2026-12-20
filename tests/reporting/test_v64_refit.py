import os
from pathlib import Path
from unittest import TestCase, skipUnless

import numpy as np

from benchmarks.reporting import v64_refit as study


class RefitTest(TestCase):
    def test_recovers_nonzero_and_zero_floors(self):
        marks = [2, 4, 8, 10, 30]
        truth = np.asarray([[.08, .115, .397], [0., .16, .256]])
        means = study.evaluate(truth, marks)
        fits = study.profile(marks, means)
        np.testing.assert_allclose(fits["free"], truth, atol=1e-11)
        np.testing.assert_allclose(fits["zero"][1], truth[1], atol=1e-11)
        np.testing.assert_allclose(study.evaluate(fits["free"], [60, 180]),
                                   study.evaluate(truth, [60, 180]), atol=1e-11)

    def test_boundary_cases_and_invalid_observations(self):
        marks = [2, 4, 8, 10]
        cases = np.asarray([[.1, .2, .3, .4], [.5, .25, .1, .01], [.5]*4])
        fits = study.profile(marks, cases)
        np.testing.assert_allclose(fits["free"][0], [.25, 0, .01])
        np.testing.assert_allclose(fits["free"][2], [.5, 0, .01])
        np.testing.assert_allclose(fits["free"][1], fits["zero"][1])
        for wrong in [[2, 8, 4, 10], [2, 4, 8, 8], [0, 2, 4, 6], marks[:2]]:
            with self.assertRaises(ValueError):
                study.profile(wrong, cases)
        for val in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                study.profile(marks, np.asarray([[val, .2, .1, .09]]))

    def test_noisy_matches_independent_grid_search(self):
        d = np.asarray([2, 4, 8, 10, 30, 60])
        values = np.asarray([[.28, .22, .185, .17, .139, .12],
                             [.26, .234, .18, .172, .112, .097]])
        fits = study.profile(d, values)
        for i, row in enumerate(values):
            for name in ("zero", "free"):
                def best(alpha):
                    reg = (d/10)**-alpha
                    options = [[0, reg@row/(reg@reg)]]
                    if name == "free":
                        options.append([row.mean(), 0])
                        interior = np.linalg.lstsq(np.stack([np.ones_like(reg), reg], axis=1),
                                                   row, rcond=None)[0]
                        if min(interior) >= 0:
                            options.append(interior)
                    return min(np.linalg.norm(row-f-a*reg) for f, a in options)
                goal = min(best(alpha) for alpha in study.GRID)
                actual = study.evaluate(fits[name][i:i+1], d)[0]
                self.assertAlmostEqual(np.linalg.norm(row-actual), goal)

    def test_joint_resampling(self):
        x = np.arange(study.early.BOARDS, dtype=float)
        means = study.board_means({2: x, 4: 2*x, 8: 5*x}, draws=15)
        self.assertEqual(means[0, 0], x.mean())
        np.testing.assert_array_equal(means[:, 0]*5, means[:, 2])
        self.assertGreater(means[:, 0].std(), 0)
        weights = study.family_weights(["a", "b", "a", "c"], draws=100)
        np.testing.assert_array_equal(weights[:, 0], weights[:, 2])
        np.testing.assert_array_equal(weights[:, :3].sum(axis=1)+weights[:, 3]-weights[:, 0], 3)
        self.assertGreater(weights.sum(axis=1).std(), 0)

    def test_negative_weights_and_smoothing(self):
        x = np.asarray([[1., 2., 3.]])
        future = np.asarray([[4., 5.]])
        logits = np.asarray([[[-2., -1.], [-.5, -.25], [.5, 1.5]]])
        bounds = study.project(x, future, logits)
        corners = []
        for a in logits[0, 0]:
            for b in logits[0, 1]:
                for c in logits[0, 2]:
                    z = np.polyval(np.polyfit(x[0], [a, b, c], 1), future[0])
                    corners.append(1/(1+np.exp(-z)))
        np.testing.assert_allclose(bounds[0, :, 0], np.min(corners, axis=0))
        np.testing.assert_allclose(bounds[0, :, 1], np.max(corners, axis=0))
        weights = study.family_weights(["a", "b", "a"], draws=8)
        results = study.game_forecasts(np.ones((3, 3, 2)), weights, [2, 4, 8], [10],
                                       np.ones((9, 3)), {})
        self.assertEqual(results["flat"]["10"]["bounds"], [1., 1.])
        self.assertAlmostEqual(results["log_positions"]["10"]["bounds"][0], 6.5/7)
        with self.assertRaises(ValueError):
            study.project(x*0, future, logits)

    def test_error_accounting(self):
        observed = {"10": dict(kl=.18, scores=dict(l1=[.25, .25]))}
        earlier = dict(observed=observed, policy={"free": {"forecasts": {"30": dict(estimate=.12)}}},
                       matches={"l1": {"free": {"30": dict(bounds=[.35, .40])}}})
        later = dict(observed, **{"30": dict(kl=.14, scores=dict(l1=[.375, .50]))})
        row = study.errors(earlier, later)["30"]
        self.assertAlmostEqual(row["policy"]["free"]["signed"], .02)
        np.testing.assert_allclose(row["matches"]["l1"]["free"]["signed_pp"], [-2.5, 15])
        np.testing.assert_allclose(row["matches"]["l1"]["free"]["absolute_pp"], [0, 15])
        later["10"] = dict(kl=.19)
        with self.assertRaises(ValueError):
            study.errors(earlier, later)

    @skipUnless(os.getenv("V64_REFIT_WORK"), "Set V64_REFIT_WORK for a CPU replay of the forecast")
    def test_replay(self):
        work = Path(os.environ["V64_REFIT_WORK"]).resolve()
        through = int(os.environ.get("V64_REFIT_CUTOFF", 10))
        path = work/f"v64/scale-eval/book-6411-refit-{through}m.json"
        self.assertEqual(study.run(work, through), study.read(path))
