import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from benchmarks.training import throughput
from benchmarks.training.split_qkv import SplitEcho


class ProjectionTimingTests(unittest.TestCase):
    def test_equal_timed_work_and_reversed_order(self):
        self.enterContext(mx.stream(mx.cpu))
        calls = []

        class Counter:
            def __init__(self, name, seed, steps, warmup, model_factory):
                model = model_factory()
                self.step_number = 0
                self.shape = (name, model.passes, isinstance(model, SplitEcho))

        def count(trainer, data, ids, batch):
            start = 0 if trainer.step_number == 0 else batch * 4
            np.testing.assert_array_equal(np.asarray(ids), np.arange(start, start + len(ids)))
            trainer.step_number += len(ids) // batch
            calls.append((trainer.shape, batch, len(ids)))
            return np.zeros((len(ids) // batch, 2))

        with patch.object(throughput, "Trainer", Counter), patch.object(throughput, "run_steps", count):
            records = list(throughput.projection_trials([mx.zeros((12288, 1))]))
        self.assertEqual(len(records), 16)
        self.assertEqual(calls[1:16:2], calls[31:16:-2])
        for i, row in enumerate(records):
            shape, batch, n = calls[i * 2 + 1]
            self.assertEqual(n, 8192)
            self.assertEqual(calls[i * 2], (shape, batch, batch * 4))
            self.assertEqual(shape, (row["name"], 2 if row["name"] == "echo" else 1, row["split"]))
            self.assertEqual(row["batch"], batch)
            self.assertEqual(row["phase"], i // 8)

    def test_rejects_partial_timing_sample(self):
        with self.assertRaises(ValueError):
            list(throughput.projection_trials([mx.zeros((12287, 1))]))
