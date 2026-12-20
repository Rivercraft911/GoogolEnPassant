import unittest

import chess
import numpy as np

from benchmarks.data.queen_distance import board_at
from benchmarks.data.v64_queen import INF, N, solve
from benchmarks.evaluation.v64_queen_solve import choose, tensors
from gep.board import encode_fen, legal_moves


def example():
    # Last index 5 represents a captured queen. Defender state 0 is mate.
    return dict(attack=np.array([[0, 2], [1, 2], [2, 5], [3, 5], [4, 5], [5, 5]]),
                defend=np.array([[-1, -1], [0, -1], [0, 1], [5, -1], [-1, -1], [-1, -1]]),
                mate=np.array([True, False, False, False, False, False]))


class FrozenSolveTests(unittest.TestCase):
    def test_mate_shortest_attack_longest_defense_capture_and_stalemate(self):
        a, d = solve(example())
        np.testing.assert_array_equal(a, [1, 3, 5, INF, INF, INF])
        np.testing.assert_array_equal(d, [0, 2, 4, INF, INF, INF])

    def test_defender_can_force_cycle_even_when_another_reply_loses(self):
        graph = example()
        action = graph["attack"][:, 0].copy()
        action[1] = 2
        a, d = solve(graph, action)
        np.testing.assert_array_equal(a, [1, INF, INF, INF, INF, INF])
        np.testing.assert_array_equal(d, [0, 2, INF, INF, INF, INF])

    def test_reject_unavailable_move_and_padding(self):
        graph = example()
        for impossible in (4, 5):
            action = graph["attack"][:, 0].copy()
            action[2] = impossible
            with self.assertRaises(ValueError):
                solve(graph, action)

    def test_clock_claim_stops_longer_mates(self):
        # Forced chain A_i -> D_i -> A_(i-1), with D_0 mate.
        attack = np.arange(53).reshape(-1, 1)
        defend = attack-1
        defend[-1, 0] = -1
        a, d = solve(dict(attack=attack, defend=defend, mate=np.arange(53) == 0))
        self.assertEqual(a[49], 99)
        self.assertEqual(d[50], INF)
        self.assertEqual(a[50], INF)

    def test_oriented_tensors_match_deployment_and_handle_black_ties(self):
        raw = (18*64 + 28)*64 + 57
        board = board_at(raw, True)
        children = np.full((1, 36), N)
        for j, move in enumerate(board.legal_moves):
            board.push(move)
            children[0, j] = board.king(True)*4096 + chess.msb(board.queens)*64 + board.king(False)
            board.pop()
        x, aux, m, legal = tensors(np.array([raw]), children)
        ids = m[..., 0]*64 + m[..., 1]
        choices, margin = choose(np.where(legal, 1., -1e9), children, ids)
        self.assertEqual(margin[0], 0.)
        for j, b in enumerate((board, board.mirror())):
            p, castle, ep, flip = encode_fen(b.fen())
            np.testing.assert_array_equal(x[0], p)
            np.testing.assert_array_equal(aux[0], [castle, ep])
            moves = legal_moves(b, flip)
            self.assertEqual(set(ids[legal]), {i for i, _ in moves})
            if j == 0:
                self.assertEqual(ids[legal].tolist(), [i for i, _ in moves])
            self.assertEqual(choices[j, 0], children[ids == moves[0][0]][0])
        self.assertNotEqual(choices[0, 0], choices[1, 0])


if __name__ == "__main__":
    unittest.main()
