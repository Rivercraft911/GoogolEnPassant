from copy import deepcopy
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from benchmarks.training import rev2_cuda_share as trial
from benchmarks.training import rev2_modal


def group():
    fits = [dict(size="book", seed=s, init=str(s), weights="w", params=982214, positions=500_000,
                 update_s=19., fit_s=20., steps=977, dev=dict(hits=3500, ce=2.)) for s in range(2)]
    return dict(solo=dict(wall_s=40.1, fits=fits), shared=dict(wall_s=30., fits=deepcopy(fits)))


class SharedTests(unittest.TestCase):
    def test_alternate_order_under_repeat(self):
        self.assertEqual(trial.schedule(False),
                         [("blunder", "solo"), ("blunder", "shared"), ("book", "shared"), ("book", "solo")])
        self.assertEqual(trial.schedule(True)[0], ("blunder", "shared"))
        self.assertEqual(trial.schedule(True)[2], ("book", "solo"))

    def test_decision_includes_wait_for_slowest_fit(self):
        records = group()
        self.assertTrue(trial.comparison(records)["passed"])
        records["shared"]["wall_s"] = 36
        self.assertFalse(trial.comparison(records)["passed"])
        records["shared"]["wall_s"] = 30
        records["shared"]["fits"][1]["dev"]["hits"] -= 83
        self.assertFalse(trial.comparison(records)["passed"])
        records["shared"]["fits"][1]["dev"].update(hits=3500, ce=2.011)
        self.assertFalse(trial.comparison(records)["passed"])

    def test_reject_non_matches(self):
        for key in ("init", "seed", "positions", "steps", "update_s", "size"):
            records = group()
            records["shared"]["fits"][0][key] = -1
            with self.assertRaises(ValueError):
                trial.comparison(records)
        records = group()
        records["solo"]["wall_s"] = 35
        with self.assertRaises(ValueError):
            trial.comparison(records)

    def test_dispatches_both_before_waiting_only_for_paired_run(self):
        calls = []
        procs = [Mock(), Mock()]
        for i, p in enumerate(procs):
            p.stdin.write.side_effect = lambda s, i=i: calls.append(i)
        with patch.object(trial, "collect", side_effect=lambda *_: calls.append("wait")), \
                patch.object(trial, "telemetry"), patch("builtins.print"):
            trial.benchmark(procs, Path(), "book", "solo", 0)
            trial.benchmark(procs, Path(), "book", "shared", 0)
        self.assertEqual(calls, [0, "wait", 1, "wait", 0, 1, "wait", "wait"])

    def test_dead_or_stale_worker_cannot_produce_a_record(self):
        p = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TimeoutError):
                trial.collect([p], Path(tmp) / "lost", time.time())
            with self.assertRaises(RuntimeError):
                trial.collect([p], Path(tmp) / "lost", time.time() + 60)

    def test_limits_and_bundle(self):
        m = Mock()
        rev2_modal.make_app(m, None, Mock(), probe_gpu="B200", cuda_share=True)
        kwargs = m.App.return_value.function.call_args.kwargs
        self.assertEqual((kwargs["cpu"], kwargs["max_containers"]), ((4., 4.), 1))
        with self.assertRaises(ValueError):
            rev2_modal.make_app(m, None, Mock(), cuda_share=True, probe_gpu="B200", host_cores=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            rev2_modal.sources(rev2_modal.ROOT, path, cuda_share=True)
            self.assertTrue((path / "benchmarks/training/rev2_cuda_share.py").is_file())
