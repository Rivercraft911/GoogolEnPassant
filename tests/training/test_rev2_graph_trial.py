import unittest

from benchmarks.training.rev2_graph_trial import assess, SEEDS


class GraphTrialTests(unittest.TestCase):
    def setUp(self):
        self.job = {"method": "reference+baseline"}
        self.refs = {}
        self.record = dict(job=dict(self.job), device="NVIDIA B200", torch="2.9.1+cu128",
                           fits={}, elapsed_s=390., setup_s=20.,
                           inputs=dict(dev_sha256="dev", shards=[dict(rows=500_000)] * 10, initials={}))
        for seed in SEEDS:
            self.record["inputs"]["initials"][str(seed)] = str(seed)
            rows = [dict(step=977*i, positions=500_000*i, order=str(i),
                         mean_batch_loss=[1., .7], train_s=15.) for i in range(1, 11)]
            ref = dict(size="blunder", params=469142, seed=seed, positions=5_000_000,
                       steps=9770, batch=512, warmup=256, optimizer="muon", precision="bf16",
                       mlx="0.32.5", dev_sha256="dev", shards=self.record["inputs"]["shards"],
                       init=str(seed), curve=rows, dev=dict(ce=1.6, hits=4200))
            self.refs[str(seed)] = ref
            self.record["fits"][str(seed)] = dict(ref, method=self.job["method"], finite=True,
                tail=288, update_s=150., elapsed_s=165., weights="w", curve=[dict(r) for r in rows],
                fp32=dict(decisions=8192, changed=0, max_value=0., max_logit=0.,
                          mean_value=0., mean_logit=0.), dev=dict(ref["dev"]))

    def score(self):
        return assess(self.job, self.refs, 450., self.record)[1]

    def test_counts_the_whole_worker(self):
        self.assertAlmostEqual(self.score()["throughput"], 450 / 390)
        self.assertTrue(self.score()["promising"])
        self.record["elapsed_s"] = 430.
        self.assertFalse(self.score()["promising"])

    def test_rejects_wrong_order_or_timing(self):
        self.record["elapsed_s"] = 330.
        with self.assertRaises(ValueError):
            self.score()
        self.record["elapsed_s"] = 390.
        self.record["fits"]["6352"]["curve"][7]["order"] = "changed"
        with self.assertRaises(ValueError):
            self.score()

    def test_no_averaging_away_a_bad_seed(self):
        row = self.record["fits"]["6351"]
        for at, key, bad in [(row["dev"], "ce", 1.62), (row["dev"], "hits", 4110),
                             (row["fp32"], "changed", 9), (row["fp32"], "max_logit", float("nan"))]:
            old = at[key]
            at[key] = bad
            self.assertFalse(self.score()["promising"])
            at[key] = old
        row["finite"] = False
        with self.assertRaises(ValueError):
            self.score()
