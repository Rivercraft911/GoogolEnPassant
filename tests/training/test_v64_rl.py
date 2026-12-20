import tempfile
import unittest
from pathlib import Path

import chess
import mlx.core as mx
import numpy as np

from benchmarks.data.v64_rl import RIVALS, TEMP, checkpoints, guard, row_key
from benchmarks.data.v64_rl_rollouts import distribution, random_stream, unpack, verify_draws
from benchmarks.training.v64_rl import objective, schedule, select, shuffled
from benchmarks.training.v64_rl_run import ARMS, batch_source, check_identity
from gep.board import encode_fen, legal_moves


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))

    def test_stop_files(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for stop in ("v63/control/STOP", "v64/STOP", "v64/rl/STOP"):
                guard(root)
                path = root / stop
                path.parent.mkdir(exist_ok=True, parents=True)
                path.touch()
                with self.assertRaises(SystemExit):
                    guard(root)
                path.unlink()

    def test_generator_refresh_and_stability_guard(self):
        self.assertEqual([batch_source(a, 1) for a in ARMS], ["parent"]*4)
        for turn in (2, 3, 4):
            self.assertEqual([batch_source(a, turn) for a in ARMS],
                             ["parent", "parent", "online", "online-shuffled"])
        with self.assertRaisesRegex(ValueError, "Invalid"):
            batch_source("stale", 5)
        row = dict(generator="parent", drift=dict(kl=.05))
        check_identity(row, dict(generator="parent"))
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            check_identity(row, dict(generator="online"))
        with self.assertRaisesRegex(ValueError, "stability"):
            check_identity(dict(row, drift=dict(kl=np.nan)), {})

    def test_family_hash_matches_input(self):
        prefix = ["e2e4", "c7c5", "g1f3", "d7d6"]
        board = chess.Board()
        for uci in prefix:
            board.push_uci(uci)
        self.assertEqual(checkpoints(prefix)[4], row_key(encode_fen(board.fen())[0]))
        self.assertEqual(checkpoints(prefix)[4], checkpoints(prefix + ["d2d4"])[4])

    def test_color_rival_preserving_outcome_derangement(self):
        scores = np.resize([0., 1., .5], 32)
        scores[6] = np.nan
        src = shuffled(scores, 24)
        indices = np.arange(len(scores))
        np.testing.assert_array_equal(np.sort(src), indices)
        np.testing.assert_array_equal(src % 4, indices % 4)
        np.testing.assert_array_equal(src == indices, ~np.isfinite(scores))
        np.testing.assert_array_equal(src, shuffled(scores, 24))
        with self.assertRaisesRegex(ValueError, "Too few"):
            shuffled(scores[:7], 24)

    def test_matched_subsampling_excludes_unusable_turns(self):
        data = dict(game=np.arange(80), eligible=np.arange(80) >= 12)
        rows = select(data, 32, 9)
        self.assertEqual(32, len(set(rows)))
        self.assertTrue(np.all(rows >= 12))
        np.testing.assert_array_equal(np.bincount(rows % 4), [8]*4)
        np.testing.assert_array_equal(rows, select(data, 32, 9))
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            select(data, 96, 9)

    def test_unfinished_and_excluded_turns_have_zero_weight(self):
        board = chess.Board()
        k = next(i for i, (_, move) in enumerate(legal_moves(board, False)) if move.uci() == "e2e4")
        g = dict(line=["e2e4", "e7e5"], opening=0, opening_plies=0, candidate_white=True,
                 rival=RIVALS[0], result="*", actions=[[0, k, .5, .4]])
        data, counts = unpack([g], 4, set(), lambda: None)
        self.assertFalse(data["eligible"].any())
        self.assertEqual(counts, dict(unfinished=1))
        self.assertEqual(data["draw"].item(), random_stream(4, 0)[0])
        data, counts = unpack([dict(g, result="1-0")], 4, {row_key(data["x"][0])}, lambda: None)
        self.assertEqual(counts, dict(excluded=1))
        with self.assertRaisesRegex(ValueError, "legal slot"):
            unpack([dict(g, actions=[[0, k+1, .5, .4]])], 4, set(), lambda: None)

    def test_audit_rejects_bad_draw_probability_or_value(self):
        p = distribution(np.array([[0., 0., -np.inf]]))
        data = dict(legal=p > 0, played=np.array([0]), draw=np.array([.3]),
                    behavior_value=np.array([.4]), prob=np.array([.5]))
        self.assertEqual(verify_draws(data, p, np.array([.4]))["near_boundary"], 0)
        for key in ("draw", "prob", "behavior_value"):
            with self.assertRaisesRegex(ValueError, "policy mismatch"):
                verify_draws({**data, key: np.array([.8])}, p, np.array([.4]))

    def test_behavior_ratio_differs_from_parent_kl(self):
        logits = mx.array([[0., 0., 99.]])
        legal = mx.array([[True, True, False]])

        def metrics(z, p, credit):
            return objective(z, legal, logits, mx.array([0]), mx.array([np.log(p)]), mx.array([credit]))

        # Current and parent agree. The sampled action had lower probability under the generator.
        _, stats = metrics(logits, .25, 1.)
        np.testing.assert_allclose(np.asarray(stats), [-1.2, 0.], atol=1e-6)
        _, stats = metrics(logits, .25, -1.)
        np.testing.assert_allclose(np.asarray(stats), [2., 0.], atol=1e-6)
        grad = mx.grad(lambda z: metrics(z, .5, 1.)[0])(logits)
        np.testing.assert_allclose(np.asarray(grad), [[-.5/TEMP, .5/TEMP, 0]], atol=1e-6)

    def test_budget_rejects_no_signal_and_overruns(self):
        s = dict(games=64, completed=64, results={"0.0": 44, "0.5": 20},
                 by_rival_color=[480, 570, 700, 610], play_s=12, replay_and_reference_s=4)
        plan = schedule(s, 8, 1)
        self.assertEqual(plan["games_per_round"], 1024)
        self.assertEqual(plan["rows_per_game"], 24)
        self.assertEqual(schedule(dict(s, by_rival_color=[400]*4), 8, 1)["rows_per_game"], 16)
        with self.assertRaisesRegex(ValueError, "diverse"):
            schedule(dict(s, results={"1.0": 64}), 8, 1)
        with self.assertRaisesRegex(ValueError, "budget"):
            schedule(s, 10000, 1)
