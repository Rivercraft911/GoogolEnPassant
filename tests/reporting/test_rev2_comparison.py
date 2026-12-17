import unittest

from benchmarks.reporting.rev2_comparison import advance, check_match, paired, timed_loss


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

    def test_timing_charges_the_cache_and_observes_probe_bounds(self):
        shards = [dict(file=str(i), sha256=str(i), rows=4) for i in range(3)]

        def trial(blend):
            curve = [dict(positions=4*i, step=i, order=str(i), train_s=10.,
                          dev=dict(ce=5. - i - blend)) for i in range(1, 4)]
            del curve[1]["dev"]
            return dict(size="book", seed=1, positions=12, batch=4, steps=3, warmup=1,
                        optimizer="muon", precision="bf16", mlx="0", dev_sha256="dev",
                        init="init", shards=shards, curve=curve, train_s=30., blend=blend)

        manifest = dict(shards=[dict(s, seconds=4.) for s in shards])
        a, b = trial(1.), trial(0.)
        report = timed_loss(a, b, manifest)
        self.assertEqual(report["teacher_s"], 12.)
        self.assertEqual(report["updates"]["change"], -1.)
        self.assertAlmostEqual(report["shared_six"]["change"], -.8)
        self.assertAlmostEqual(report["single"]["change"], .2)
        taper = dict(a, teacher_adjustment="fade",
                     curve=[dict(r, teacher_share=v) for r, v in zip(a["curve"], [1., 1., 0.])])
        self.assertEqual(timed_loss(taper, b, manifest)["teacher_s"], 8.)
        manifest["shards"][0]["seconds"] = 14.
        self.assertIsNone(timed_loss(a, b, manifest)["single"])
        with self.assertRaises(ValueError):
            timed_loss(b, a, manifest)
        with self.assertRaises(ValueError):
            timed_loss(dict(a, train_s=2), b, manifest)
        manifest["shards"].reverse()
        with self.assertRaises(ValueError):
            timed_loss(a, b, manifest)
