from hashlib import sha256
import unittest

from benchmarks.reporting.echo2_gate import decide


def trials():
    rows = []
    for seed in (5901, 5902, 5903):
        first = sha256(f"shuffle{seed}".encode()).hexdigest()
        shared = dict(seed=seed, inference="centered", batch=128, params=469398,
                      source="a" * 64, first_pass=first, init=sha256(str(seed).encode()).hexdigest(),
                      dev_positions=8192, train_s=240., hits=3000, unscored=1100)
        rows.append(dict(shared, model="full128", order=first, positions=1_000_000,
                         steps=7813, ce=2.))
        rows.append(dict(shared, model="replay128", order=sha256(f"extra{seed}".encode()).hexdigest(),
                         positions=1_187_500, steps=9278, ce=1.95))
    return rows


class Echo2GateTests(unittest.TestCase):
    def test_two_wins_and_ties_in_time_hits_and_engine_pass(self):
        rows = trials()
        rows[1].update(ce=2.02, train_s=245., hits=2999)
        rows[5].update(train_s=235., hits=3001)
        result = decide(rows[::-1], 0.)
        self.assertTrue(result["passed"])
        self.assertEqual(result["seeds_with_lower_loss"], 2)
        self.assertAlmostEqual(result["mean_ce_delta"], -.08 / 3)

    def test_each_requirement_independently_blocks_launch(self):
        for rule, changes in (("time", [{"train_s": 240.01}]), ("hits", [{"hits": 2999}]),
                              ("engine", []), ("mean_loss", [{"ce": 2.2}]),
                              ("seeds", [{"ce": 2.}, {"ce": 2.}])):
            with self.subTest(rule=rule):
                rows = trials()
                for i, values in enumerate(changes):
                    rows[2 * i + 1].update(values)
                result = decide(rows, -.01 if rule == "engine" else .1)
                self.assertFalse(result["passed"])
                self.assertEqual([k for k, v in result["requirements"].items() if not v], [rule])

    def test_malformed_evidence_cannot_pass(self):
        for key, bad in dict(source="0" * 64, first_pass="0" * 64, init="0" * 64,
                             order="", seed=5902, steps=9277, positions=1_187_456,
                             train_s=0., ce=float("nan"), hits=8000, unscored=-1).items():
            with self.subTest(field=key), self.assertRaises(ValueError):
                rows = trials()
                rows[1][key] = bad
                decide(rows, 0.)
        with self.assertRaises(ValueError):
            decide(trials()[:-1], 0.)
        with self.assertRaises(ValueError):
            decide(trials(), float("inf"))
