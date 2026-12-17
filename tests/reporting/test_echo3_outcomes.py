import unittest

import numpy as np

from benchmarks.reporting.echo3 import change, played_and_marginal


class OutcomeReportTests(unittest.TestCase):
    def test_temperature_and_masked_marginal(self):
        logits = np.log([[[1., 2., 1.], [2., 2., 4.], [1., 1., 98.]]])
        played, marginal = played_and_marginal(logits, [[.75, .25, 0]], .5, [1], [2])
        np.testing.assert_allclose(played, [-np.log(.5)])
        np.testing.assert_allclose(marginal, [-np.log(.9 * .25 + .1 * .5)])

    def test_openings_stay_intact_and_decisions_are_weighted(self):
        result = change([0., 2., 4., 2.], [0., 0., 0., 0.], [0, 0, 0, 1])
        self.assertEqual(result["ci95"], [2., 2.])
        result = change([1., 1., 1., 0.], [0., 0., 0., 0.], [0, 0, 0, 1])
        self.assertEqual(result["delta"], .75)
        self.assertEqual(result["ci95"], [0., 1.])
