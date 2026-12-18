import unittest

from benchmarks.reporting.rev2_gate import SCHEDULE, check_record, differences, match_checks


class ConfirmationTest(unittest.TestCase):
    def test_match_thresholds_on_lower_scores(self):
        results = dict(cap=320, opening_families=256, games=1536, observed_score_bounds=[.55, .57],
                       paired_bootstrap_95pct=[.51, .59],
                       by_run=[dict(games=512, observed_score_bounds=[v, v + .02])
                               for v in (.51, .64, .50)])
        self.assertTrue(all(match_checks(results).values()))
        for key, value, check in (("observed_score_bounds", [.5499, .58], "score"),
                                  ("paired_bootstrap_95pct", [.50, .61], "lower_bound")):
            self.assertFalse(match_checks(dict(results, **{key: value}))[check])
        results["by_run"][0]["observed_score_bounds"][0] = .5
        self.assertFalse(match_checks(results)["seed_majority"])
        with self.assertRaises(ValueError):
            match_checks(dict(results, games=1535))

    def test_pair_cases_by_key_and_keep_all_seeds_together(self):
        same = [dict(x=True, y=False), dict(x=False, y=True), dict(y=True, x=True)]
        ref = [dict(y=False, x=True), dict(y=True, x=False), dict(x=True, y=True)]
        estimate = differences(same, ref, 2, .01)
        self.assertEqual(estimate["ci95"], [0., 0.])
        self.assertTrue(estimate["lower_clears_margin"])
        same[0]["x"] = False
        self.assertFalse(differences(same, ref, 2, .01)["within_margin"])
        estimate = differences(same, ref, 2, .2)
        self.assertTrue(estimate["within_margin"])
        self.assertFalse(estimate["lower_clears_margin"])
        ref[2]["z"] = ref[2].pop("x")
        with self.assertRaisesRegex(ValueError, "cases"):
            differences(same, ref, 2, .01)

    def test_verify_training_contract(self):
        blend = dict(variant="echo", blend=.8, method="raw")
        ok = dict(**SCHEDULE, inference="rev2", params=469142, size="blunder", seed=1, passes=2,
                  shards=["shard"], dev_sha256="dev", variant="echo", blend=.8)
        args = (blend, "blunder", 1, ["shard"], "dev")
        check_record(ok, *args)
        extra = dict(ok, auxiliary="regret", auxiliary_weight=.25)
        check_record(extra, dict(blend, auxiliary="regret"), *args[1:])
        with self.assertRaises(ValueError):
            check_record(extra, *args)
        with self.assertRaisesRegex(ValueError, "Control"):
            check_record(dict(extra, auxiliary="regret_shuffled"),
                         dict(blend, auxiliary="regret_shuffled"), *args[1:])
        shares = [.8] * 10 + [.72, .56, .40, .24, .08] + [0.] * 5
        faded = dict(ok, teacher_adjustment="fade", curve=[dict(teacher_share=v) for v in shares])
        check_record(faded, dict(blend, method="fade"), *args[1:])
        faded["curve"][-1]["teacher_share"] = .8
        with self.assertRaisesRegex(ValueError, "schedule"):
            check_record(faded, dict(blend, method="fade"), *args[1:])
        for changes in (dict(params=471029), dict(blend=0.), dict(variant="repeat"),
                        dict(teacher_export="wrong"), dict(labels_sha256="wrong"),
                        dict(teacher_adjustment="permute"), dict(batch=128), dict(positions=9_999_999),
                        dict(seed=2), dict(shards=["other"]), dict(warmup=32), dict(order_seed=27000)):
            with self.assertRaises(ValueError):
                check_record(dict(ok, **changes), *args)
