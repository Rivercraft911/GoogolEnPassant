import unittest

import numpy as np

from benchmarks.reporting import v64_correct as report


class PilotVerdict(unittest.TestCase):
    def test_shuffle_averaging_and_parent_pairing(self):
        values = {"parent": [3., 2.]}
        for arm, base in (("edited", 4.), ("unedited", 3.), ("replay", 2.)):
            for i, key in enumerate(report.names(arm)):
                values[key] = [base+i, base-1+i]
        summary = report.contrast(values)
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["edited"], 4.)
        self.assertEqual(summary["versus"]["unedited"]["ci95"], [1., 1.])
        self.assertEqual(summary["versus"]["parent"]["by_seed"], [1., 2.])

    def test_both_direct_controls_are_required_even_if_safety_passes(self):
        def panel(delta):
            return {"versus": {k: {"change": delta, "ci95": [-.02, .01]} for k in report.CONTROLS}}
        moves = dict(shared=dict(errors=panel(-.01)), ordinary=dict(score=panel(0)))
        safety = dict(metrics={k: panel(0) for k in report.LIMITS})
        controls = ("unedited", "replay")
        games = dict(results={f"edited-vs-{k}": dict(observed_score_bounds=[.55, .56],
                                                     grouped=dict(paired_bootstrap_95pct=[.51, .59]))
                              for k in controls},
                     transfer={r: {k: dict(bounds=[0., 0.]) for k in controls} for r in ("l1", "pawn")})
        result = report.verdict(moves, games, safety)
        self.assertTrue(result["advance"])
        self.assertEqual(result["possible_safety_regressions"]["parent"], ["puzzles"])
        games["results"]["edited-vs-replay"]["observed_score_bounds"] = [.54, .56]
        self.assertFalse(report.verdict(moves, games, safety)["advance"])

    def test_uncertain_ordinary_scores_are_reported(self):
        values = {"parent": np.array([0., 1.])}
        for arm in report.ARMS:
            for key in report.names(arm):
                values[key] = np.array([1., 0.]) if arm == "edited" else np.array([0., 1.])
        result = report.contrast(values)
        self.assertEqual(result["versus"]["parent"]["change"], 0.)
        self.assertEqual(result["versus"]["parent"]["ci95"], [-1., 1.])


class MissingScores(unittest.TestCase):
    def test_ungraded_choice_is_never_a_negative_without_both_checks(self):
        from benchmarks.reporting.v64_correct_omitted import opportunities
        data = dict(teacher=np.tile([.7, .3], (5, 1)),
                    target=np.array([[.4, .6], [.65, .35], [.72, .28], [.72, .28], [.7, .3]]),
                    score=np.array([[-1., .8], [-1., .9], [.4, .9], [.4, .6], [.7, .8]]))
        book = np.array([0, 0, 0, 1, 0])
        result = opportunities(data, book, np.array([[.2, .4], [.14, -.1], [.4, .3], [.3, .3], [0., 0.]]))
        g = result["groups"]
        self.assertEqual(g["shared"]["rows"], 4)
        self.assertEqual(g["missing"]["rows"], 2)
        self.assertEqual(g["missing"]["first_win_reversed"], 1)
        self.assertEqual(g["missing"]["stable_wins"], 1)
        self.assertEqual(g["missing_changed"]["stable_wins"], 1)
        self.assertEqual(g["broad"]["stable_wins"], 2)
        self.assertEqual(g["narrow"]["stable_wins"], 1)
        self.assertAlmostEqual(g["missing"]["mass"], .32)


class LearnedPreferences(unittest.TestCase):
    def test_third_move_can_remain_top(self):
        from benchmarks.reporting.v64_correct_mechanism import preference

        logits = np.array([[0., 1., 2.], [4., 0., 1.]])
        result = preference(logits, np.array([0, 0]), np.array([1, 2]))
        np.testing.assert_array_equal(result["log_odds"], [1., -3.])
        np.testing.assert_array_equal(result["chose_alternate"], [False, False])
        np.testing.assert_array_equal(result["chose_teacher"], [False, True])
        np.testing.assert_allclose(np.log(result["prob_alternate"]/result["prob_teacher"]),
                                   result["log_odds"])

    def test_probability_can_rise_while_share_of_alternatives_falls(self):
        from benchmarks.reporting.v64_correct_mechanism import preference, residual

        logits = np.log([[.8, .1, .1], [.6, .12, .28], [.2, .8, 1e-10]])
        values = preference(logits, np.zeros(3, int), np.ones(3, int))
        other = residual(values, np.array([True, True, False]))
        np.testing.assert_allclose(other["prob_others"], [.1, .28])
        np.testing.assert_allclose(other["conditional_alternate"], [.5, .3])
        np.testing.assert_array_equal(other["chose_other"], [False, False])

    def test_third_move_can_fix_or_introduce_errors_across_shuffles(self):
        from benchmarks.reporting.v64_correct_mechanism import difficulty

        moves = {"parent": np.zeros(4), "teacher": np.zeros(4), "archive": np.ones(4)}
        scores = {"parent": np.array([.4, .8, .5, .4]), "archive": np.array([.5, .8, .2, .8])}
        for arm in report.ARMS:
            for key in report.names(arm):
                moves[key] = np.array([2, 2, 0, 1])
                scores[key] = np.array([.6, .5, .5, .8])
        result = difficulty(np.log([.8, 1., .5, .4]), scores, moves)
        self.assertEqual(result["close"]["boards"], 2)
        self.assertEqual(result["close"]["parent_errors"], 1)
        self.assertEqual(result["close"]["edited"]["repaired"], 2)
        self.assertEqual(result["close"]["edited"]["added"], 2)
        self.assertEqual(result["close"]["edited"]["other"], 4)
        self.assertAlmostEqual(result["middle"]["sum_archive_gain"], -.3)
        self.assertEqual(result["far"]["edited"]["selected"], 2)
