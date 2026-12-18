from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import chess
import mlx.core as mx

from benchmarks.evaluation import rev2_dev_checks as dev


def fit(seed, variant):
    return dict(inference="rev2", size="blunder", variant=variant, params=12, passes=2, seed=seed,
                positions=4, steps=1, batch=4, warmup=1, optimizer="muon", precision="bf16", mlx="0",
                shards=[dict(rows=4)], curve=[dict(positions=4, step=1, order=str(seed))],
                init=str(seed), dev_sha256=dev.SOURCES[dev.DEV], weights_sha256=f"{variant}-{seed}")


class DevChecks(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.enterContext(redirect_stdout(StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_matching_and_seed_order(self):
        a, b = ([fit(i, name) for i in [1, 2]] for name in ["feedback", "echo"])
        dev.matched(a, b)
        for bad in (b[::-1], b[:1], b[:1] * 2, [b[0], dict(b[1], auxiliary="regret")],
                    [b[0], dict(b[1], init="changed")]):
            with self.assertRaises(ValueError):
                dev.matched(a, bad)
        forecast = dict(a[0], parent="same", forecast_sha256="fixed", rate=.1, order="a")
        dev.matched([dict(forecast, arm="features")], [dict(forecast, arm="scalar")])
        for key in ("order", "parent", "forecast_sha256"):
            with self.assertRaises(ValueError):
                dev.matched([forecast], [dict(forecast, **{key: "changed"})])

    def test_slim_dev_requires_both_arms_and_all_seeds_to_match(self):
        a, b = ([dict(fit(i, name), dev_sha256=dev.SLIM_DEV) for i in (1, 2)]
                for name in ("feedback", "echo"))
        dev.matched(a, b)
        with self.assertRaisesRegex(ValueError, "Unmatched dev_sha256"):
            dev.matched(a[:1], [fit(1, "echo")])
        with self.assertRaisesRegex(ValueError, "Different recipes"):
            dev.matched([a[0], fit(2, "feedback")], [b[0], fit(2, "echo")])
        with self.assertRaisesRegex(ValueError, "Wrong ordinary"):
            dev.matched([dict(a[0], dev_sha256="unknown")], [dict(b[0], dev_sha256="unknown")])

    def test_endgame_flags_keep_black_perspective(self):
        table = Mock()
        table.probe_wdl.side_effect = [2, 0]
        starts = ["8/8/8/8/8/1k6/2p5/K7 b - - 0 1", "8/8/8/8/8/4k3/4P3/K7 b - - 0 1"]
        summary, values = dev.endgames(lambda bs: [chess.Move.from_uci(m) for m in ("c2c1q", "e3e2")],
                                       starts, table)
        self.assertEqual(values, dict(wins=[True], draws=[True]))
        self.assertEqual(summary["seed"], 6002)

    def test_changed_dev_file_rejected_before_loading_cases(self):
        path = self.root / dev.DEV
        path.parent.mkdir(parents=True)
        path.write_text("different boards")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            dev.panels(self.root)

    def model(self, seed, variant):
        path = self.root / (variant + str(seed))
        path.mkdir()
        weights = path / "model.safetensors"
        weights.write_text(path.name)
        dev.save(path / "model.json", dict(fit(seed, variant), weights_sha256=dev.digest(weights)))
        return path

    @patch("benchmarks.training.rev2.load_model", side_effect=lambda path: path.parent.name)
    @patch.object(dev, "panels")
    def test_resume_and_reference_reuse(self, panels, load):
        a, b = ([self.model(i, name) for i in (1, 2)] for name in ("feedback", "echo"))
        ordinary = Mock(return_value=({}, dict(loss=[1.2], hits=[True])))
        tactics = Mock(side_effect=[InterruptedError()])
        panels.return_value = dict(ordinary=ordinary, puzzles=tactics,
                                   endgames=lambda model: ({}, dict(wins=[False], draws=[True])))
        out, cache = self.root / "out", self.root / "cache"
        with self.assertRaises(InterruptedError):
            dev.run(self.root, a, b, out, cache)
        tactics.side_effect = lambda model: ({}, dict(puzzles=[model.startswith("feedback")]))
        report = dev.run(self.root, a, b, out, cache)
        self.assertEqual(report["paired"]["puzzles"]["by_seed"], [1., 1.])
        self.assertEqual(ordinary.call_count, 4)
        load.reset_mock()
        dev.run(self.root, a[:1], b[:1], self.root / "other", cache)
        load.assert_not_called()
        path = next(cache.glob("*/ordinary.json"))
        record = dev.read(path)
        record["record"]["cases"]["loss"] = [0.]
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "Changed cached panel"):
            dev.run(self.root, a, b, out, cache)
