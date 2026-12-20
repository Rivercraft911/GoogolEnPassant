import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import v64_forks as f


class ForkTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.donor, self.branch = f.directories(self.root, 6411, 2)
        self.donor.mkdir(parents=True)
        self.request = dict(device="metal", seed=6411, selection=f.INDEX, positions=10_000_000)
        self.spec = dict(seed=6411, size="book", variant="echo", blend=.8, batch=512, passes=2,
                         warmup=256, params=982214, optimizer="muon", precision="bf16",
                         positions=10_000_000, steps=19540, prefix_blocks=15, shards=[{}]*20)
        self.state = self.donor / "state-0.safetensors"
        self.state.write_bytes(b"optimizer")
        self.doc = dict(state=self.state.name, sha256=digest(self.state), spec=self.spec,
                        curve=[dict(step=i*977, positions=i*500000) for i in (1, 2, 3)])
        save(self.donor/"request.json", self.request)
        save(self.donor/"progress.json", self.doc)

    def test_rotating_file_cannot_change_captured_bytes(self):
        path = f.capture(self.root, 6411, 2)
        self.state.write_bytes(b"next")
        (self.donor/"progress.json").write_text(json.dumps({}))
        self.assertEqual(read(path)["progress"], self.doc)
        self.assertEqual(f.capture(self.root, 6411, 2), path)
        self.assertEqual((self.branch/"plateau.safetensors").read_bytes(), b"optimizer")
        (self.branch/"plateau.safetensors").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Different plateau"):
            f.capture(self.root, 6411, 2)

    def test_reject_early_late_or_different_donor(self):
        for changed in (dict(curve=self.doc["curve"][:2]), dict(curve=self.doc["curve"]*2),
                        dict(state="state-1.safetensors"), dict(spec={**self.spec, "params": 123}),
                        dict(spec={**self.spec, "prefix_blocks": 2})):
            with self.assertRaisesRegex(ValueError, "Wrong donor"):
                f.validate({**self.doc, **changed}, self.request, 6411, 2)
        with self.assertRaisesRegex(ValueError, "Wrong donor"):
            f.validate(self.doc, {**self.request, "selection": "old"}, 6411, 2)
        self.state.write_bytes(b"next")
        with self.assertRaisesRegex(ValueError, "Rotated"):
            f.capture(self.root, 6411, 2)

    def test_stop_and_off_protocol_budget(self):
        (self.root/"v64/STOP").touch()
        with self.assertRaises(SystemExit):
            f.capture(self.root, 6411, 2)
        with self.assertRaises(KeyError):
            f.directories(self.root, 6411, 180)
