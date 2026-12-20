from functools import partial

from benchmarks.training import v64_attention as study
from tests.training.test_v64_geometry import GeometryFixture, cpu


class AttentionStudy(GeometryFixture):
    def test_replication_and_longer_schedule(self):
        blocks = [dict(b, rows=500_000) for b in self.blocks]
        short = [study.schedule(arm, blocks) for arm in study.ARMS[:2]]
        for row, n in zip(short, (6, 12), strict=True):
            self.assertEqual((row["steps"], row["seed"], row["shape"]["heads"]), (3908, 6412, n))
            self.assertEqual(row["optimizer"], "batched_muon")
            self.assertEqual(row["params"], study.PARAMETERS[n])
        long = study.schedule("long", blocks*5)
        self.assertEqual((long["optimizer"], long["bias"]), ("muon", "ordinary"))
        self.assertEqual((long["params"], long["steps"], long["seed"]), (997958, 19540, 6411))
        with self.assertRaises(ValueError):
            study.schedule("long", blocks)
        with self.assertRaises(ValueError):
            study.build(dict(long, optimizer="batched_muon"))
        with self.assertRaises(ValueError):
            study.schedule("twelve", blocks*5)

    def test_control_initialization(self):
        six = study.schedule("six", self.blocks, 2)
        expected = cpu("reference", 6412, 8)
        network = study.build(six, cpu=True)
        hash_params = lambda t: study.rev2.fingerprint(t.params["weights"])
        self.assertEqual(hash_params(expected), hash_params(network))
        make = partial(study.shapes.Trainer, "echo", 6411, 19540, "muon", "bf16", 256)
        original = make(model_factory=partial(study.rev2.build, "book", "echo"))
        plain = make(model_factory=partial(study.shapes.PlainBook, study.SHAPES[6]))
        self.assertEqual(hash_params(original), hash_params(plain))
        twelve = study.schedule("twelve", self.blocks, 2)
        trial = study.heads.build(twelve, factory=study.shapes.PlainBook)
        self.assertEqual(hash_params(trial), hash_params(study.build(twelve, cpu=True)))

    def test_restart_after_partial_batch(self):
        for arm, shards in (("twelve", self.blocks), ("long", self.blocks*5)):
            spec = study.schedule(arm, shards, 2)
            direct, resumed = self.root/arm, self.root/(arm+"-resume")
            run = partial(study.train, self.root/"manifest.json", spec=spec, cpu=True)

            def stop():
                if (resumed/"progress.json").exists():
                    raise InterruptedError

            run(direct, stop=lambda: None)
            with self.assertRaises(InterruptedError):
                run(resumed, stop=stop)
            run(resumed, stop=lambda: None)
            run(resumed, stop=lambda: None)
            rows = [study.read(root/"model.json") for root in (direct, resumed)]
            for field in ("order", "tensors_sha256", "mean_batch_loss"):
                self.assertEqual(*[[r[field] for r in row["curve"]] for row in rows])
            self.assertEqual(study.count_params(study.load(resumed/"model.safetensors")), 997958)
            (resumed/"model.safetensors").write_bytes(b"change")
            with self.assertRaises(ValueError):
                study.load(resumed/"model.safetensors")
