import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from gep.scale import commit, restore, segments
from gep.scale_core import ARCH, run_steps


class TinyPlayer(nn.Module):
    """Exercise both optimizer groups and mixed precision with a tiny network."""

    def __init__(self):
        super().__init__()
        self.blocks = [nn.Linear(4, 4)]
        self.head = nn.Linear(4, 4)

    def __call__(self, pieces, aux, moves, legal):
        block = self.blocks[0]
        hidden = block(pieces.astype(block.weight.dtype))
        out = self.head(hidden.astype(mx.float32))
        return mx.where(legal, out[:, :3], -1e9), out[:, 3], None


class ScaleTests(unittest.TestCase):
    def test_first_split_preserves_batch_boundaries(self):
        rows, batch = 500_000, 1024
        for first in (True, False):
            sizes = [min(batch, stop - i) for start, stop in segments(rows, batch, first)
                     for i in range(start, stop, batch)]
            self.assertEqual(sizes, [batch] * 488 + [288])
        self.assertEqual(segments(rows, batch, True)[0], (0, 64 * batch))

    @patch.dict(ARCH, {"tiny": TinyPlayer})
    def test_resume_matches_continuous_updates_with_short_tail(self):
        with tempfile.TemporaryDirectory() as directory, mx.stream(mx.cpu):
            path = Path(directory)
            rng = np.random.default_rng(701)
            order = mx.array(rng.permutation(64).astype(np.int32))
            data = [mx.array(rng.normal(size=(64, 4)).astype(np.float32)), mx.zeros((64, 2)),
                    mx.zeros((64, 3, 2)), mx.ones((64, 3), dtype=mx.bool_),
                    mx.full((64, 3), 1 / 3), mx.full((64,), .6)]
            config = dict(seed=701, steps=10, optimizer="muon", precision="bf16", warmup=3)
            uninterrupted, _ = restore(path, config, "tiny")
            keys = [key for key, _ in tree_flatten(uninterrupted.params)]
            full = run_steps(uninterrupted, data, order, 7)
            self.assertEqual(keys, [key for key, _ in tree_flatten(uninterrupted.params)])
            split, _ = restore(path, config, "tiny")
            prefix = run_steps(split, data, order[:35], 7)
            record = commit(split, path, 35, None, {})
            # In particular test the order opposite the one used when saving.
            tensors = mx.load(str(path / record["resume"]))
            reversed_keys = dict(reversed(list(tensors.items())))
            with patch("gep.scale_core.mx.load", return_value=reversed_keys):
                resumed, previous = restore(path, config, "tiny")
            self.assertEqual(keys, [key for key, _ in tree_flatten(resumed.params)])
            self.assertEqual(previous, record)
            self.assertEqual(resumed.step_number, 5)
            tail = run_steps(resumed, data, order[35:], 7)
            self.assertEqual(resumed.step_number, 10)
            self.assertEqual([o.state["step"].item() for o in resumed.opt.optimizers], [10, 10])
            np.testing.assert_allclose(np.concatenate([prefix, tail]), full, atol=1e-6)

            def tensors(trainer):
                return dict(tree_flatten((trainer.params, trainer.opt.state)))

            expected, actual = tensors(uninterrupted), tensors(resumed)
            self.assertEqual(expected.keys(), actual.keys())
            for key in expected:
                np.testing.assert_allclose(actual[key], expected[key], atol=1e-6, err_msg=key)
            end = commit(resumed, path, 64, previous, {})
            self.assertTrue((path / end["resume"]).is_file())
            self.assertFalse((path / previous["resume"]).exists())
            self.assertTrue((path / previous["weights"]).is_file())
            (path / end["resume"]).write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "Corrupted checkpoint"):
                restore(path, config, "tiny")
