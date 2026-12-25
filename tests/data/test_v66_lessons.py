import unittest

import chess
import numpy as np

try:
    import mlx.core
except ImportError:
    mlx = None


@unittest.skipIf(mlx is None, "Book tools import MLX")
class Lessons(unittest.TestCase):
    def test_minimum_interventions(self):
        from benchmarks.data.v64_queen import solve
        from benchmarks.data.v66_lessons import classify, layers
        # Defender 0 is mate, 1 is stalemate, 2 has two options, 4 captures.
        # The attacker at 5 can spend now or loop and spend on the next turn.
        attack = np.array([[0, 7], [1, 0], [2, 4], [4, 3], [7, 7], [5, 0], [6, 4], [7, 7]])
        defend = np.array([[-1, -1], [-1, -1], [0, 1], [2, -1], [7, -1], [5, -1], [6, -1], [-1, -1]])
        graph = dict(attack=attack, defend=defend, mate=np.arange(8) == 0)
        graph["optimal_a"], graph["optimal_d"] = solve(graph)
        action = attack[:, 0]
        cost, must, choices, _ = classify(graph, action)
        self.assertEqual(cost.tolist(), [0, 1, 1, 2, -1, 1, -1, -1])
        self.assertEqual(np.flatnonzero(must).tolist(), [1, 3])
        self.assertEqual(choices[must].tolist(), [1, 1])
        self.assertEqual(list(layers(graph, action))[-1][1][3], 5)

    def test_99_ply_horizon(self):
        from benchmarks.data.v64_queen import solve, INF
        from benchmarks.data.v66_lessons import classify
        attack = np.arange(52)[:, None]
        defend = (attack-1).copy()
        defend[-1] = -1
        graph = dict(attack=attack, defend=defend, mate=np.arange(52) == 0)
        graph["optimal_a"], graph["optimal_d"] = solve(graph)
        cost, _, _, (a, d) = classify(graph, attack[:, 0])
        self.assertEqual((a[49], d[50], cost[50]), (99, INF, -1))

    def test_mate_suffix_stops_at_first_choice_and_opening(self):
        from benchmarks.data.v66_lessons import forced_suffix
        g = dict(reason="CHECKMATE", line="f2f3 e7e5 g2g4 d8h4".split(), opening_plies=0)
        results = list(forced_suffix(g))
        self.assertEqual([(m.uci(), k) for b, m, k in results], [("d8h4", 1)])
        self.assertEqual(list(forced_suffix(dict(g, opening_plies=4))), [])
        self.assertEqual(list(forced_suffix(dict(g, reason="STALEMATE"))), [])
        with self.assertRaises(ValueError):
            list(forced_suffix(dict(g, line=g["line"][:-1])))

    def test_pawnless_mask_covers_all_symmetries(self):
        from benchmarks.data.v66_exclusions import eligible, placement_keys
        x = np.zeros(64, np.uint8)
        x[[1, 22, 40]] = [6, 5, 12]
        x = x.reshape(8, 8)
        deny = {placement_keys(x)[0]}
        for k in range(4):
            self.assertFalse(eligible(np.rot90(x, k), deny))
        x[2, 6] = 1
        deny = {placement_keys(x)[0]}
        self.assertFalse(eligible(x[:, ::-1], deny))
        self.assertTrue(eligible(np.rot90(x), deny))

    def test_quiet_drops_forcing_and_one_option_positions(self):
        from benchmarks.data.v66_lessons import quiet
        for fen in ("8/P7/8/3k4/8/8/4K3/8 w - - 0 1",
                    "k7/1P6/8/8/8/8/8/K7 b - - 0 1"):
            self.assertIsNone(quiet(chess.Board(fen), None))
