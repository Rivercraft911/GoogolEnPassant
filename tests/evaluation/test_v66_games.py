import unittest
from unittest.mock import patch

import numpy as np

try:
    import mlx.core
except ImportError:
    mlx = None


@unittest.skipIf(mlx is None, "MLX required for the arena")
class DepthGames(unittest.TestCase):
    def test_seats_and_cap_bounds(self):
        from benchmarks.evaluation.v66_games import points
        results = ["1-0", "0-1", "0-1", "1-0", "1/2-1/2", "*", "*", "1-0"]
        games = [dict(result=s, candidate_white=i % 2 == 0) for i, s in enumerate(results)]
        np.testing.assert_array_equal(points(games), [[1, 1], [0, 0], [.25, .75], [0, .5]])

    def test_selection_is_conservative_and_deterministic(self):
        from benchmarks.evaluation.v66_games import choose_depths
        def pick(*rows):
            return choose_depths({str(k): dict(observed_score_bounds=v)
                                  for k, v in zip((3, 4, 8), rows)}, 8)
        self.assertEqual(pick([.4, .4], [.4, .5], [.4, .8]), dict(primary=3, high=4))
        self.assertEqual(pick([.4, .9], [.5, .6], [.6, .6]), dict(primary=8, high=8))
        self.assertEqual(pick([.4, .9], [.5, .6], [.3, .8]), dict(primary=4, high=4))
        with self.assertRaises(ValueError):
            choose_depths({}, 8)

    def test_calls_are_bounded_and_separate(self):
        from benchmarks.evaluation import v66_games as g
        with (patch.object(g.v66, "at_depth", side_effect=lambda path, d: d),
              patch.object(g.v66, "identity", return_value={}),
              patch.object(g, "choices", side_effect=lambda net, rows: [net] * len(rows)) as call):
            stop = []
            a, pa = g.load(None, ("same", 2), lambda: stop.append(1))
            b, pb = g.load(None, ("same", 5), lambda: stop.append(1))
            self.assertEqual((pa["eval_passes"], pb["eval_passes"]), (2, 5))
            self.assertEqual(b(list(range(13))), [5]*13)
            self.assertEqual(a(list(range(24))), [2]*24)
            self.assertEqual((len(stop), call.call_count), (4, 4))
