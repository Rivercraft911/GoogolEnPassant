from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    import mlx.core as mx
except ImportError:
    mx = None


@unittest.skipIf(mx is None, "MLX needed for Book")
class Run(unittest.TestCase):
    def test_no_clock_reset(self):
        from benchmarks.training import v66_run as r
        with (tempfile.TemporaryDirectory() as tmp, patch.object(r, "contract", return_value={}),
              patch.object(r, "time", return_value=1000) as now):
            work = Path(tmp)
            with r.session(work, start=True) as (_, stop):
                self.assertAlmostEqual(stop.left(), 28800, delta=1)
            now.return_value += 28000
            with r.session(work, start=True) as (_, stop):
                self.assertAlmostEqual(stop.left(), 800, delta=1)
                (work/"v66/STOP").touch()
                with self.assertRaises(SystemExit):
                    stop()
                (work/"v66/STOP").unlink()
            now.return_value += 800
            with self.assertRaises(TimeoutError), r.session(work, start=True):
                self.fail("Should have stopped before entering")

    def test_artifact_integrity_and_reload(self):
        from benchmarks.training import v66_run as r
        from benchmarks.models.rev2 import build
        with tempfile.TemporaryDirectory() as tmp, mx.stream(mx.cpu):
            path = Path(tmp)/"test/model.safetensors"
            net = build("book", "echo")
            meta = dict(inference="rev2", size="book", variant="echo", passes=2,
                        params=982214, round=2, rl_decisions=64)
            result = dict(steps=1, rows=32, drift=dict(kl=.001), completed=64, games=64)
            data = dict(x=np.zeros((32, 64), np.int32), game=np.arange(32), ply=np.arange(32))
            ledger = dict(order=list(range(32)), source=list(range(64)), passes=[2])
            r.store(path, net, result, ledger, data, meta)
            record = r.verify(path, meta)
            self.assertEqual(record["fingerprint"], r.rev2.fingerprint(net.parameters()))
            with self.assertRaises(ValueError):
                r.verify(path, dict(meta, round=3))
            path.with_name("actions.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                r.verify(path, meta)

    def test_pilot_and_round_separation(self):
        from benchmarks.training import v66_run as r
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            self.assertNotEqual(r.model_path(work, "control", 1), r.model_path(work, "reasoning", 1))
            with self.assertRaises(ValueError):
                r.model_path(work, "control", 5)
            with self.assertRaises(ValueError):
                r.model_path(work, "outside", 2)
