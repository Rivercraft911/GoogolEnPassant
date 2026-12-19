import math
import unittest

import mlx.core as mx
import numpy as np

from benchmarks.models.rev2 import build
from benchmarks.reporting import rev2_uncertain as depth


class UncertainDepthTest(unittest.TestCase):
    def test_odds_use_second_pass_legal_moves_only(self):
        two = [[1., 1., 50], [math.log(2), 0., np.nan], [np.nan, 2., -.5]]
        three = [[0., 3., 500], [-1., 1., np.nan], [4., -2., 0.]]
        legal = np.array([[1, 1, 0], [1, 1, 0], [0, 1, 0]], dtype=bool)
        picks, close = depth.choices(two, three, legal)
        np.testing.assert_array_equal(close, [True, False, False])
        np.testing.assert_array_equal(picks["when_close"], [1, 0, 1])
        np.testing.assert_array_equal(picks["mean_logits"], [1, 1, 1])
        self.assertFalse(depth.choices([[1]], [[2]], np.array([[True]]))[1][0])
        for invalid in (legal[:, :2], ~legal, np.zeros_like(legal), legal.astype(int)):
            with self.assertRaises(ValueError):
                depth.choices(two, three, invalid)

    def test_shared_state_matches_each_fixed_depth(self):
        with mx.stream(mx.cpu):
            for size in ("blunder", "book"):
                model = build(size, "echo")
                inputs = (mx.array([list(range(13))*4+[0]*12, [0]*64]), mx.array([[0, 0], [1, 2]]),
                          mx.array([[[0, 1], [3, 5]], [[5, 14], [3, 4]]]),
                          mx.array([[True, True], [True, False]]))
                picks, _ = depth.collect(model, [inputs], lambda: None)
                self.assertEqual(model.passes, 2)
                for i, k in ((2, "two"), (3, "three")):
                    model.passes = i
                    direct = model(*inputs)[0]
                    np.testing.assert_array_equal(picks[k], np.asarray(direct).argmax(1))

    def test_count_decisions_but_pair_on_complete_lines(self):
        flags = dict(two=[True, False], three=[False, True], when_close=[True, True])
        results = [(flags, [False, True, True, False, True])] * 3
        known = {d: dict(puzzles=dict(candidate=.5)) for d in ("2", "3")}
        stats = depth.summarize(results, known, "puzzles")
        self.assertEqual((stats["decisions"], stats["close"], stats["cases"]), (15, 9, 2))
        lift = stats["comparisons"]["when_close"]
        self.assertEqual((lift["gained"], lift["lost"], lift["change"]), (3, 0, .5))
        known["2"]["puzzles"]["candidate"] = .9
        with self.assertRaises(AssertionError):
            depth.summarize(results, known, "puzzles")
