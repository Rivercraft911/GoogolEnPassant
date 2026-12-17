import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from gep.evaluation.evaluate import calibrate, measure
from gep.training.tactics import adjust


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.logits = mx.array([[1., 2., 0.], [1., 0., 2.], [1., 2., 0.]])
        scores = np.array([[.8, .8, -1.], [1., -1., 0.], [0., .3, -1.]])
        p = mx.array([[.5, .5, 0.], [1., 0., 0.], [0., 1., 0.]])
        win = np.zeros_like(scores, bool)
        bad = np.zeros_like(scores, bool)
        win[1, 0] = True
        bad[1, 2] = True
        bad[2, :] = True
        self.truth = p, scores, bad, win, np.array([False, True, False])

    def test_top_ties_and_only_avoidable_errors(self):
        row, picks = measure(self.logits, self.truth, np.array([0, 0, 0]))
        self.assertEqual(picks.tolist(), [1, 2, 1])
        self.assertEqual((row["hits"], row["changed"], row["gained"], row["lost"]), (2, 3, 1, 1))
        self.assertEqual((row["allowed"], row["avoidable"]), (1, 1))
        self.assertEqual((row["can_mate"], row["mated_opponent"]), (1, 0))

    def test_shared_state_can_correct_an_unsafe_move(self):
        attack = mx.array([[0., 0., 0.], [5., 0., 0.], [0., 0., 0.]])
        danger = mx.array([[0., 0., 0.], [0., 0., 5.], [0., 0., 0.]])
        policy = adjust(self.logits, attack, danger, 3.)
        row, _ = measure(policy, self.truth)
        self.assertEqual((row["hits"], row["mated_opponent"], row["allowed"]), (3, 1, 0))

    def test_calibration_tie_and_fallback(self):
        low = mx.full(self.logits.shape, -20.)
        wrong = mx.array([[0., 0., 18.], [0., 0., 0.], [0., 0., 0.]])
        with patch("gep.evaluation.evaluate.predict", return_value=(self.logits, low, low)):
            result = calibrate(None, None, self.truth)
            self.assertTrue(result["passed"])
            self.assertEqual(result["threshold"], 6.)
        with patch("gep.evaluation.evaluate.predict", return_value=(self.logits, wrong, low)):
            result = calibrate(None, None, self.truth)
            self.assertFalse(result["passed"])
            self.assertEqual(result["threshold"], 3.)
