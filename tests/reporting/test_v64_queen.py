import unittest
from unittest.mock import Mock

import numpy as np

from benchmarks.reporting.v64_queen import CONTROLS, continuation_changes, exposure, gates, grid, paired
from benchmarks.reporting.v64_queen_misses import first_loss


def synthetic(finish, control):
    return grid(dict(finish=finish, **{k: control for k in CONTROLS}))


class ReviewTests(unittest.TestCase):
    def test_terminal_event_and_promotion_context_of_first_loss(self):
        row = dict(fen="5K2/3k4/Q7/8/8/8/8/8 w - - 0 1", wdl=2)
        game = dict(**row, line=["a6b6", "d7c8", "f8e7"])
        tb = Mock()
        tb.probe_wdl.side_effect = [-2, 2]
        self.assertEqual(first_loss(row, game, tb), "before_no_bishop_stalemate")
        row = dict(fen="8/P7/8/8/8/2B5/4K3/7k w - - 0 1", wdl=2)
        tb.probe_wdl.side_effect = [0]
        self.assertEqual(first_loss(row, dict(**row, line=["a7a8q"]), tb), "after_bishop_live")

    def test_churn_with_unchanged_first_decisions(self):
        before = dict(action=np.array([[1, 2, 3, 4]]), a=np.array([[3, 100, 100, 1]]))
        after = dict(action=np.array([[1, 2, 5, 6]]), a=np.array([[100, 3, 1, 100]]))
        self.assertEqual(continuation_changes(after, before),
                         dict(action_changes=[2], gained_with_same_move=[1], broken_with_same_move=[1]))

    def test_training_exposure_follows_any_defense_and_only_chosen_attacks(self):
        graph = dict(groups=np.array([10, 20, 30, 40, 50]),
                     defend=np.array([[-1, -1], [4, 0], [1, -1], [5, -1], [4, -1], [-1, -1]]))
        action = np.arange(6)
        np.testing.assert_equal(exposure(graph, action, {10}), [1, 1, 1, 0, 0, 0])
        action[1] = 4
        np.testing.assert_equal(exposure(graph, action, {10}), [1, 0, 0, 0, 0, 0])

    def test_opposite_seed_effects_cancel_before_resampling(self):
        a = np.array([[1, 0], [0, 1]], bool)
        effect = paired(a, ~a)
        self.assertEqual(effect["change"], 0)
        self.assertEqual(effect["paired_95"], [0, 0])
        self.assertEqual(effect["gains"], effect["losses"])

    def test_exact_gain_requires_both_parents_and_all_mean_controls(self):
        a = np.ones((2, 128), bool)
        improved = synthetic(a, ~a)
        unchanged = synthetic(a, a)
        flat = dict(pawn_wins=unchanged, pawn_draws=unchanged)
        self.assertEqual(gates(improved, flat), dict(queen_pass=True, transfer_pass=False, screen=True))
        improved["finish_minus"]["wdl"]["change"] = 0
        self.assertFalse(gates(improved, flat)["screen"])
        mixed = synthetic(a, np.stack([a[0], ~a[0]]))
        self.assertFalse(gates(mixed, flat)["queen_pass"])

    def test_pawn_screen_checks_saved_draws(self):
        a = np.ones((2, 128), bool)
        improved = synthetic(a, ~a)
        unchanged = synthetic(a, a)
        transfer = dict(pawn_wins=improved, pawn_draws=unchanged)
        self.assertTrue(gates(unchanged, transfer)["transfer_pass"])
        transfer["pawn_draws"] = synthetic(~a, a)
        self.assertFalse(gates(unchanged, transfer)["screen"])


if __name__ == "__main__":
    unittest.main()
