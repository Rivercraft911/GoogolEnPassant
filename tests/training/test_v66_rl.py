import tempfile
from pathlib import Path
import unittest

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:
    mx = None


@unittest.skipIf(mx is None, "MLX required for Book")
class Learning(unittest.TestCase):
    def test_assignment_sampling_and_placebo(self):
        from benchmarks.data.v66_rollouts import assignment
        from benchmarks.training.v66_rl import eligible_per_game, select, shuffle_outcomes, strata
        template = assignment(128, 5, 652)
        self.assertEqual(np.unique(template, return_counts=True)[1].tolist(), [32, 64, 32])
        np.testing.assert_array_equal(template[::2], template[1::2])
        scores = np.arange(len(template), dtype=float)
        scores[13] = np.nan
        source = shuffle_outcomes(scores, template, 555)
        self.assertEqual(np.flatnonzero(source == np.arange(128)).tolist(), [13])
        np.testing.assert_array_equal(source % 4, np.arange(128) % 4)
        np.testing.assert_array_equal(template[source], template)
        np.testing.assert_array_equal(np.sort(source), np.arange(128))
        data = dict(game=np.repeat(np.arange(128), 17), eligible=np.tile(np.arange(17) < 16, 128))
        self.assertEqual(eligible_per_game(data, template), [16]*12)
        rows = select(data, template, 8, 42)
        self.assertEqual(rows.shape, (32, 32))
        self.assertTrue(data["eligible"][rows].all())
        d = template[data["game"][rows]]
        self.assertTrue((d == d[:, :1]).all())
        for _, games in strata(template):
            self.assertEqual(np.isin(data["game"][rows], games).sum(), len(games)*8)
        with self.assertRaises(ValueError):
            select(data, template, 24, 42)

    def test_training_budget_includes_grading(self):
        from benchmarks.training.v66_rl import schedule, ARMS
        sample = dict(games=64, completed=64, play_s=12, replay_s=1, reference_s=11, drift_s=3,
                      train_s=10, rows=1024, eligible_per_game=[24]*12)
        pilot = {k: sample for k in ARMS}
        choice = schedule(pilot, 28800)
        self.assertEqual(choice["games"], 1024)
        self.assertEqual(choice["quota"], 16)
        self.assertEqual(schedule(pilot, choice["projected_s"]["1024"]-1)["games"], 512)
        with self.assertRaises(ValueError):
            schedule(pilot, 7200)
        with self.assertRaises(ValueError):
            schedule(dict(pilot, placebo=dict(sample, completed=57)), 28800)

    def test_alternate_compiled_depths_share_one_adam(self):
        from benchmarks.training.v66_rl import update
        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.passes = 2
                self.weight = mx.array([.01, -.02, .03])
            def __call__(self, x, aux, m, legal):
                z = self.weight * x[:, :3]
                for _ in range(self.passes):
                    z = mx.roll(z, 1, axis=-1) * .8
                return (z,)
        with mx.stream(mx.cpu):
            depths = [4, 2, 3, 4, 3, 2, 2, 3]
            n = 32*len(depths)
            rng = np.random.default_rng(5)
            data = dict(x=rng.normal(size=(n, 3)).astype(np.float32), aux=np.zeros((n, 2), np.int32),
                        m=np.zeros((n, 3, 2), np.int32), legal=np.ones((n, 3), bool),
                        prob=np.full(n, 1/3), prior=np.zeros((n, 3), np.float32),
                        played=rng.integers(0, 3, n, np.int32))
            credit = rng.normal(size=n).astype(np.float32)
            a, b, c = Tiny(), Tiny(), Tiny()
            first = update(a, data, credit, depths, lambda: None)
            second = update(b, data, credit, depths, lambda: None, compiled=False)
            update(c, data, credit, [2]*len(depths), lambda: None)
            np.testing.assert_allclose(first["mean_losses"], second["mean_losses"], atol=1e-7)
            np.testing.assert_allclose(np.asarray(a.weight), np.asarray(b.weight), atol=1e-8)
            self.assertGreater(np.max(np.abs(np.asarray(a.weight)-np.asarray(c.weight))), 1e-6)
            self.assertEqual((first["steps"], a.passes), (8, 2))

    def test_replay_and_probabilities(self):
        from benchmarks.data import v66_rollouts as play
        class Tiny:
            def __init__(self, depth):
                self.passes = depth
            def __call__(self, x, aux, m, legal):
                return m[:, :, 1].astype(mx.float32)*(.01*self.passes), mx.zeros((len(x),)), None
        with mx.stream(mx.cpu), tempfile.TemporaryDirectory() as tmp:
            lines = ["e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6".split()]
            rivals = {k: Tiny(2) for k in play.RIVALS}
            actors = {3: Tiny(3)}
            stop = lambda: None
            games, _ = play.collect(Path(tmp), actors, rivals, lines, 29, np.array([3, 3]), "test", stop)
            data, scores, stats = play.records(games, 29, actors, rivals["180m"], set(), stop)
            self.assertEqual(stats["completed"], 2)
            self.assertEqual(set(stats["audit"]), {"3"})
            self.assertTrue(np.isfinite(scores).all())
            self.assertTrue((data["legal"].sum(1)[data["eligible"]] >= 2).all())
            with self.assertRaises(ValueError):
                play.records(games, 29, {3: Tiny(2)}, rivals["180m"], set(), stop)
            games[0]["actions"][0][2] = 0
            with self.assertRaises(ValueError):
                play.unpack(games, 29, set(), stop)
