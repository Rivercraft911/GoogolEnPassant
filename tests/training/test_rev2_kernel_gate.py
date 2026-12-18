import unittest

from benchmarks.training.rev2_kernel_gate import METHODS, paired_runs


class KernelDecisionTests(unittest.TestCase):
    def setUp(self):
        job = dict(gpu="B200", mode="fewer_waits")
        name = "relative+muon"
        self.name = name
        base = dict(init="a", params=469142, update_s=10., fit_s=12., positions=500_000,
                    size="blunder", steps=977, dev=dict(hits=3600, ce=1.93))
        fast = dict(base, update_s=8., fit_s=10.)
        parity = {"blunder": {"fp32": {}, "bf16": {}}}
        details = {name: dict(parity=parity)}

        def run(j, methods):
            screen = dict(winner=name, timings={k: [float(8 if k == name else 10)]*5 for k in methods},
                          resume_max_error=.000001, diagnostics=details)
            return dict(job=j, screen=screen, elapsed_s=31., device="NVIDIA B200", mlx="0.32.5",
                        fits={"blunder": {"baseline": dict(base), name: dict(fast)}})

        self.first = run(job, METHODS)
        self.second = run(dict(job, implementation=name, seed=6391), ("baseline", name))
        self.second["variants"] = {"echo": {"passed": True}}

    def grade(self):
        return paired_runs(self.first, self.second, {"blunder"}, {"echo"})

    def test_requires_both_trials_per_size_and_actual_architecture(self):
        self.assertEqual(self.grade(), self.name)
        with self.assertRaisesRegex(ValueError, "book"):
            paired_runs(self.first, self.second, {"book"}, {"echo"})
        with self.assertRaisesRegex(ValueError, "reinject"):
            paired_runs(self.first, self.second, {"blunder"}, {"reinject"})
        self.first["fits"]["blunder"][self.name]["dev"] = dict(hits=3600, ce=1.95)
        with self.assertRaisesRegex(ValueError, "blunder"):
            self.grade()

    def test_do_not_infer_speed_from_step_counts_or_one_seed(self):
        self.second["screen"]["timings"][self.name] = [11.] * 5
        with self.assertRaisesRegex(ValueError, "speed"):
            self.grade()
        self.second["screen"]["timings"][self.name] = [8.] * 5
        self.second["fits"]["blunder"][self.name]["fit_s"] = 12.1
        with self.assertRaisesRegex(ValueError, "blunder"):
            self.grade()

    def test_bad_seed_or_resume_blocks_activation(self):
        self.second["job"]["seed"] = 6390
        with self.assertRaisesRegex(ValueError, "seed"):
            self.grade()
        self.second["job"]["seed"] = 6391
        self.first["screen"]["resume_max_error"] = None
        with self.assertRaisesRegex(ValueError, "resume"):
            self.grade()
