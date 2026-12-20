from unittest import TestCase

import numpy as np

from benchmarks.training import v64_focus as study
from benchmarks.reporting import v64_focus as report


class PolicyTest(TestCase):
    def test_equal_total_changed_mass_and_conditional_ratios(self):
        teacher = np.array([[.25, .4, .35, 0], [.7, .1, .2, 0], [1., 0., 0., 0.]], np.float32)
        q = np.array([[.4, .32, .28, 0], [.56, .28, .16, 0], [1., 0., 0., 0.]], np.float32)
        focused, f = study.adjust(q, teacher, "focus")
        uniform, u = study.adjust(q, teacher, "uniform")
        np.testing.assert_allclose(focused[0], [.7, .16, .14, 0])
        np.testing.assert_array_equal(focused[1:], q[1:])
        self.assertEqual(f["disagreements"], 1)
        self.assertAlmostEqual(f["moved"], .3)
        self.assertAlmostEqual(f["moved"], u["moved"])
        self.assertAlmostEqual(u["coefficient"], .3/(.6+.44))
        self.assertGreater(uniform[1, 0], q[1, 0])
        for changed in (focused, uniform):
            np.testing.assert_array_equal(changed.argmax(1), q.argmax(1))
            np.testing.assert_array_equal(changed[:, 3], 0)
            np.testing.assert_allclose(changed[:2, 1]/changed[:2, 2], q[:2, 1]/q[:2, 2])

    def test_tied_and_saturated_targets(self):
        q = np.array([[.5, .5], [.8, .2]], np.float32)
        for arm in study.ARMS:
            same, stats = study.adjust(q, q, arm)
            np.testing.assert_array_equal(same, q)
            self.assertEqual(stats["moved"], 0)
            changed, info = study.adjust(np.eye(2, dtype=np.float32), q, arm)
            self.assertEqual(info["disagreements"], 1)
            self.assertEqual(info["moved"], 0)
            np.testing.assert_array_equal(changed, np.eye(2))
            with self.assertRaisesRegex(ValueError, "target"):
                study.adjust(q, q*.9, arm)

    def test_whole_panel_counts_include_unchanged_moves(self):
        slots = dict(l1=np.array([0, 0, 0, 0]), blend=np.array([0, 0, 1, 1]),
                     focus=np.array([0, 0, 1, 2]), uniform=np.array([1, 0, 0, 0]),
                     control=np.array([0, 0, 0, 1]))
        points = {k: np.stack([v*100, v*200], axis=1) for k, v in slots.items()}
        outcome = report.changes(slots, points)
        self.assertEqual(outcome["choices_on_disagreements"]["focus"], dict(l1=0, blend=1, other=1))
        focus = outcome["effects"]["focus-uniform"]
        self.assertEqual(focus["same"]["change"], -.05)
        self.assertEqual(focus["different"]["change"], .15)
        self.assertEqual(focus["all"]["change"], .05)
        self.assertEqual(focus["shallow"]["change"], .025)

    def test_refuse_reuse_of_a_different_dose(self):
        curves = {arm: [dict(order="x", adjustment=dict(arm=arm, rows=2, disagreements=1, target=.2,
                                                       moved=.2))] for arm in study.ARMS}
        study.matched(curves, 0)
        curves["focus"][0]["adjustment"]["moved"] += .1
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            study.matched(curves, 0)
