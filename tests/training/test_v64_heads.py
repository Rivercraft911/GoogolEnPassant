from benchmarks.training import v64_heads as heads
from tests.training.test_v64_geometry import GeometryFixture


class AttentionTest(GeometryFixture):
    def test_match_sizes_and_schedule(self):
        for key, shape in heads.SPECS.items():
            spec = heads.setup(key, self.blocks, batch=2)
            state = heads.build(spec, factory=heads.shapes.PlainBook)
            self.assertEqual(state.size, heads.PARAMS[key])
            self.assertEqual((spec["positions"], spec["steps"]), (12, 8))
            self.assertEqual(shape.layers, len(state.model.blocks))
        other = heads.shapes.trainer("128x8", steps=8)
        standard = heads.build(heads.setup("128x8", self.blocks, batch=2), factory=heads.shapes.PlainBook)
        self.assertEqual(heads.rev2.fingerprint(standard.params["weights"]),
                         heads.rev2.fingerprint(other.params["weights"]))
        for bad_key in ("reference", "144x3", "128x4"):
            with self.assertRaises(ValueError):
                heads.setup(bad_key, self.blocks)
        with self.assertRaises(ValueError):
            heads.setup("144x9", [*self.blocks[:-1], dict(self.blocks[-1], rows=5)])

    def test_resume_and_inference(self):
        spec = heads.setup("144x9", self.blocks, batch=2)
        direct, replay = self.root/"direct", self.root/"replay"

        def run(out, stop=lambda: None):
            heads.train(self.root/"manifest.json", out, spec, stop, factory=heads.shapes.PlainBook)

        def stop():
            if (replay/"progress.json").exists():
                raise InterruptedError

        run(direct)
        with self.assertRaises(InterruptedError):
            run(replay, stop)
        run(replay)
        run(replay)
        row = heads.read(replay/"model.json")
        heads.geometry.verify(spec, row)
        for field in ("mean_batch_loss", "tensors_sha256", "order"):
            self.assertEqual([r[field] for r in heads.read(direct/"model.json")["curve"]],
                             [r[field] for r in row["curve"]])
        self.assertEqual(heads.count_params(heads.load(replay/"model.safetensors")), 990_070)
        with self.assertRaises(ValueError):
            heads.train(self.root/"manifest.json", replay, dict(spec, passes=3), lambda: None)
        (replay/"model.safetensors").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            heads.load(replay/"model.safetensors")

    def test_extension(self):
        reference = dict(kl=.3, weights="a")
        nine = dict(kl=.297, weights="b")
        report = dict(study="id", parent=heads.PREVIOUS, protocol="v59",
                      fits={"reference": reference, "144x9": nine})
        old = dict(protocol="v59", fits=dict(reference=reference))
        self.assertTrue(heads.eligible(report, old, "id", "b"))
        self.assertFalse(heads.eligible(report, old, "id", "c"))
        self.assertFalse(heads.eligible(report, old, "other", "b"))
        self.assertFalse(heads.eligible(report, dict(old, protocol="new"), "id", "b"))
        for x in (.29701, .3, float("nan"), -1):
            nine["kl"] = x
            self.assertFalse(heads.eligible(report, old, "id", "b"))
