from types import SimpleNamespace
import unittest

from benchmarks.reporting.rev2_passes import challenger, override


class PassTest(unittest.TestCase):
    def test_override_restores_the_trained_depth_even_when_stopped(self):
        model = SimpleNamespace(passes=2)
        self.assertEqual(override(model, 4, lambda m: m.passes), 4)
        self.assertEqual(model.passes, 2)
        with self.assertRaises(ZeroDivisionError):
            override(model, 3, lambda m: 1/0)
        self.assertEqual(model.passes, 2)
        for bad in (True, 3., 0, 5):
            with self.assertRaises(ValueError):
                override(model, bad, lambda m: m.passes)

    def test_altered_model_gets_opponent_score_bounds_and_interval(self):
        refs, games = [], []
        for seed in range(3):
            a = dict(seed=seed, weights_sha256=f"w{seed}", metadata_sha256=f"m{seed}", passes=2)
            refs.append(dict(seed=seed, weights=f"w{seed}", metadata=f"m{seed}"))
            games.append(dict(candidate=a, opponent=dict(a, trained_passes=2, passes=3), games=640,
                              observed_score_bounds=[.625, .6875], summary_sha256=str(seed)))
        match = dict(by_run=games, games=1920, wins=960, losses=360, draws=480, incomplete=120,
                     observed_score_bounds=[.625, .6875], grouped=dict(families=320,
                         paired_bootstrap_95pct=[.5, .75]))
        data = challenger(match, 3, refs)
        self.assertEqual(data["wins"], 360)
        self.assertEqual(data["bounds"], [.3125, .375])
        self.assertEqual(data["ci95"], [.25, .5])
        self.assertEqual(data["seeds"], [data["bounds"]] * 3)
        games[-1]["opponent"]["weights_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "same weights"):
            challenger(match, 3, refs)
