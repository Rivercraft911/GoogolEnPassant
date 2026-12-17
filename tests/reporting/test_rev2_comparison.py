import unittest

from benchmarks.reporting.rev2_comparison import advance, check_match, paired


class ComparisonTest(unittest.TestCase):
    def test_resamples_boards_after_averaging_seeds(self):
        result = paired([[1., 0], [0, 1]], [[0, 0], [0, 0]], samples=200)
        self.assertEqual(result["ci95"], [.5, .5])
        self.assertEqual(result["cases"], 2)
        result = paired([[1., 1], [0, 0]], [[0, 0], [1, 1]], samples=200)
        self.assertEqual(result["ci95"], [0., 0.])
        self.assertEqual(result["by_seed"], [1., -1.])
        with self.assertRaises(ValueError):
            paired([[1]], [[0], [0]])
        with self.assertRaises(ValueError):
            paired([[float("nan")]], [[0]])

    def test_order_and_last_batch(self):
        a = dict(size="blunder", seed=123, positions=10, batch=4, steps=4, warmup=3,
                 optimizer="muon", precision="bf16", mlx="0", dev_sha256="dev", init="init",
                 shards=[dict(rows=5), dict(rows=5)],
                 curve=[dict(positions=5, step=2, order="x"), dict(positions=10, step=4, order="y")])
        check_match(a, dict(a, variant="memory"))
        for change in (dict(seed=124), dict(warmup=5), dict(init="other"), dict(steps=3),
                       dict(curve=[a["curve"][0], dict(a["curve"][1], order="z")])):
            with self.assertRaises(ValueError):
                check_match(a, dict(a, **change))

    def test_screen_requires_both_controls_and_minimum_effect(self):
        a = dict(seeds=[6121, 6122, 6123], positions=65536, candidate=dict(variant="sink"),
                 reference=dict(variant="echo"), hits=dict(change=-.002),
                 loss=dict(change=-.010, by_seed=[-.02, -.02, .01], ci95=[-.015, -.001]))
        b = dict(a, reference=dict(variant="fixed_sink"))
        self.assertTrue(advance(a, b))
        self.assertFalse(advance(a, dict(b, loss=dict(b["loss"], ci95=[-.01, 0]))))
        self.assertFalse(advance(dict(a, hits=dict(change=-.003)), b))
        self.assertFalse(advance(dict(a, loss=dict(a["loss"], change=-.009)), b))
        self.assertFalse(advance(a, dict(b, loss=dict(b["loss"], by_seed=[0, .01, -.04]))))
        with self.assertRaises(ValueError):
            advance(a, dict(b, candidate=dict(variant="other")))
