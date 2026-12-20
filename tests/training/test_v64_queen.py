import unittest

import chess
import numpy as np

from benchmarks.data.v64_queen import INF, cpu
from benchmarks.training.v64_queen import encode, pick_families, probe


class LessonTests(unittest.TestCase):
    def test_only_delayed_failures_with_a_repair_are_selected(self):
        # Among five White failures one loses WDL immediately, one cannot be
        # repaired, one exceeds the remaining clock and one is reserved.
        graph = dict(
            optimal_a=np.array([3, 3, 3, 3, 3]),
            optimal_d=np.array([2, INF, 4, 2, 4]),
            attack=np.array([[0, 2], [1, 2], [0, 3], [0, 4], [0, 2]]),
            groups=np.array([5, 6, 7, 8, 9]),
        )
        policy = dict(
            a=np.array([[INF]*5, [3]*5]),
            d=np.array([[INF, INF, 8, INF, 99], [2, INF, 4, 2, 4]]),
            action=np.array([[0, 1, 0, 0, 0]]*2),
        )
        choices, stats = probe(graph, policy, [5, 6, 7, 8])
        self.assertEqual(stats, dict(failed=5, direct_wdl_errors=1, repairable=3,
                                    delayed_repairable=2, eligible=1, eligible_families=1,
                                    different=1, disjoint=1))
        np.testing.assert_array_equal(choices, [[0, 0]])

    def test_families_remain_distinct_across_colors_and_orientations(self):
        allowed = np.array([[0, 0], [1, 0], [0, 1], [0, 2], [1, 3]])
        groups = np.array([5, 5, 9, 7])
        result = pick_families(allowed, groups, np.random.default_rng(1), 3)
        self.assertEqual(set(groups[result[:, 1]]), {5, 7, 9})

    def test_controls_are_matched_and_legally_oriented(self):
        cpu()
        board = chess.Board("8/5Q2/8/8/8/8/5K1k/8 w - - 0 1")
        rows = []
        other = chess.Board("8/4Q3/8/8/8/8/5K1k/8 w - - 0 1")
        for b in (board, other.mirror()):
            moves = [m.uci() for m in b.legal_moves]
            rows.append(dict(fen=b.fen(), finish=moves[1:3], wdl=moves[1:],
                             distance=moves[3:4], subset=moves[4:6]))
        data, masks = encode(rows)
        np.testing.assert_equal(masks["finish"], data["good"])
        self.assertTrue(masks["finish"][:, 1:3].all())
        self.assertTrue(masks["subset"][:, 4:6].all())
        self.assertTrue(masks["distance"][:, 3].all())
        rows[0]["subset"].pop()
        with self.assertRaises(ValueError):
            encode(rows)


if __name__ == "__main__":
    unittest.main()
