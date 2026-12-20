from contextlib import redirect_stdout
from functools import partial
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx
import numpy as np

from benchmarks.training import v64_geometry as study
from benchmarks.training.rev2_batched_muon import batched_muon
from gep.models.backbone import count_params
from gep.training.scale_core import Trainer


def cpu(key, seed, steps, *, resume=None):
    with batched_muon():
        return Trainer("echo", seed, steps, "muon", "bf16", 256, resume=resume,
                       model_factory=partial(study.construct, key))


class GeometryFixture(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.enterContext(redirect_stdout(StringIO()))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.blocks = []
        for i in range(4):
            p = self.root/f"part-{i}.npz"
            x = np.zeros((3, 64), np.uint8)
            x[:, [4, 60]] = [6, 12]
            x[:, 9+i] = [1, 2, 3]
            moves = np.zeros((3, 80, 2), np.uint8)
            moves[:, :2, :] = [[4, 3], [4, 5]]
            score = np.full((3, 80), -1, np.float32)
            score[:, :2] = [.55, .51]
            soft = np.zeros_like(score)
            soft[:, :2] = [.45, .55]
            np.savez(p, x=x, aux=np.zeros((3, 2), np.uint8), m=moves,
                     count=np.full(3, 2, np.uint8), score=score, teacher=soft)
            self.blocks.append(dict(file=p.name, rows=3, sha256=study.digest(p)))


class GeometryTest(GeometryFixture):
    def test_replay_and_export(self):
        self.replay("128x4", 965430)

    def test_regional_replay_and_export(self):
        self.replay("inner2", 976390)

    def replay(self, key, params):
        state = cpu(key, study.SEED, 8)
        spec = study.setup(key, self.blocks, state.size, batch=2)
        init = study.rev2.fingerprint(state.params["weights"])
        direct, resume = self.root/"direct", self.root/"resume"
        study.train(self.root, direct, spec, init, lambda: None, build=cpu)
        def interrupt():
            if (resume/"progress.json").exists():
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            study.train(self.root, resume, spec, init, interrupt, build=cpu)
        study.train(self.root, resume, spec, init, lambda: None, build=cpu)
        for folder in (direct, resume):
            row = study.read(folder/"model.json")
            study.verify(spec, row)
            self.assertEqual(row["steps"], 8)
            self.assertEqual(row["positions"], 12)
            self.assertEqual(count_params(study.load(folder/"model.safetensors")), params)
        def stamps(folder):
            return [r["tensors_sha256"] for r in study.read(folder/"model.json")["curve"]]
        self.assertEqual(stamps(direct), stamps(resume))
        with self.assertRaises(ValueError):
            study.verify(spec, dict(row, curve=row["curve"][:-1]))
        with self.assertRaises(ValueError):
            study.train(self.root, self.root/"wrong", spec, "bad", lambda: None, build=cpu)

    def test_only_selected_candidates(self):
        for k in study.KEYS:
            model = study.construct(k)
            spec = study.setup(k, self.blocks, count_params(model), batch=2)
            self.assertEqual(spec["shape"]["layers"], len(model.blocks))
        with self.assertRaises(ValueError):
            study.setup("160x5", self.blocks, 977146)
        with self.assertRaises(ValueError):
            study.setup("inner1", self.blocks, 976390)
