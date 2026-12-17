import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import numpy as np

from benchmarks.models.rev2 import build
from benchmarks.training import rev2_endgames as eg
from benchmarks.training.rev2 import load_model
from gep.board import encode_fen
from gep.models.backbone import count_params
from gep.training.core import digest, save_json


def record(board):
    actions = {m.uci(): 0 for m in board.legal_moves if m.promotion in (None, chess.QUEEN)}
    actions[next(iter(actions))] = 2
    return dict(fen=board.fen(), wdl=2, actions=dict(reversed(actions.items())))


class EndgameTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.legal = mx.array([[True, True, True, False]])
        self.good = mx.array([[True, True, False, False]])
        self.parent = mx.array([[0., 0., 0., 100.]])

    def test_two_targets_with_full_forward_kl(self):
        z = mx.array([[0., np.log(3.), np.log(4.), -100.]])
        expected = dict(mass=np.log(2.), uniform=-np.mean(np.log([1/8, 3/8])))
        kl = np.mean(np.log((1/3) / np.array([1/8, 3/8, 4/8])))
        for arm in eg.ARMS:
            total, metrics = eg.loss(z, self.legal, self.good, self.parent, arm)
            np.testing.assert_allclose(np.asarray(metrics), [expected[arm], kl], atol=1e-6)
            self.assertAlmostEqual(float(total.item()), expected[arm] + kl, places=6)

    def test_mass_has_no_preference_when_all_moves_are_good(self):
        z = mx.array([[2., 1., 0., 99.]])
        for arm in eg.ARMS:
            grad = np.asarray(mx.grad(lambda x: eg.loss(x, self.legal, self.legal, z, arm)[0])(z))
            self.assertEqual(grad[0, 3], 0.)
            if arm == "mass":
                np.testing.assert_allclose(grad, 0., atol=1e-6)
            else:
                self.assertGreater(grad[0, 0], 0.)
                self.assertLess(grad[0, 2], 0.)

    def test_queen_only_alignment_and_validation(self):
        row = record(chess.Board("4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1"))
        row["actions"] = {u: 2 if u == "b2a1q" else 0 for u in row["actions"]}
        data = eg.encode([row], set())
        np.testing.assert_array_equal(data["m"][data["good"]], [[chess.B7, chess.A8]])
        with self.assertRaisesRegex(ValueError, "WDL"):
            eg.encode([dict(row, wdl=0)], set())
        row["actions"]["b2a1n"] = row["actions"].pop("b2a1q")
        with self.assertRaisesRegex(ValueError, "Legal moves"):
            eg.encode([row], set())

    def test_symmetry_and_multiple_exclusions(self):
        rows, paths = [], []
        board = chess.Board()
        for uci in ("e2e4", "c7c5", "g1f3"):
            board.push_uci(uci)
            rows.append(record(board))
            x = encode_fen(board.fen())[0].reshape(8, 8)
            path = self.folder / f"{uci}.npz"
            np.savez(path, x=x[:, ::-1].reshape(1, 64))
            paths.append(path)
        data = eg.encode(rows, eg.exclusions(paths[:2]))
        np.testing.assert_array_equal(data["row"], [2])
        with self.assertRaisesRegex(ValueError, "No candidate"):
            eg.encode(rows, eg.exclusions(paths))

    def test_synthetic_pair_and_stop_at_partial_batch(self):
        mx.random.seed(613)
        net = build("blunder", "echo")
        parent = self.folder / "parent.safetensors"
        net.save_weights(str(parent))
        metadata = parent.with_suffix(".json")
        save_json(metadata, dict(inference="echo", params=count_params(net), positions=3,
                                 weights_sha256=digest(parent)))
        rows = [record(chess.Board()) for _ in range(3)]
        candidate = self.folder / "candidate.jsonl"
        candidate.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with patch.multiple(eg, PARENT=digest(parent), METADATA=digest(metadata),
                            CANDIDATE=digest(candidate)):
            eg.run(parent, candidate, self.folder, [42], [], "cpu", lambda: None)
            candidate.write_text("changed")
            with self.assertRaisesRegex(ValueError, "File changed"):
                eg.run(parent, candidate, self.folder, [42], [], "cpu", lambda: None)
        reports = []
        for arm in eg.ARMS:
            path = self.folder / f"blunder-{arm}-42" / "model.safetensors"
            load_model(path)
            reports.append(eg.read(path.with_suffix(".json")))
            self.assertEqual(reports[-1]["steps"], 1)
            self.assertEqual(reports[-1]["positions"], 3)
        self.assertEqual(reports[0]["order"], reports[1]["order"])
        data = eg.encode(rows, set())
        checks = []

        def check():
            checks.append(True)
            if len(checks) == 2:
                raise SystemExit("Stop requested")

        with self.assertRaisesRegex(SystemExit, "Stop requested"):
            eg.adapt(net, data, eg.predict(net, data), np.arange(3), "mass", batch=2, check=check)
