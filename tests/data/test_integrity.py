import json
from pathlib import Path
import tempfile
import unittest

import chess
import numpy as np

from gep.data.prepare import build
from gep.training.peer import _load
from gep.data.simulate import label
from gep.training.tactics import read_labels
from gep.training.core import digest, labeled


def lesson(**value):
    ev = dict(depth=18, knodes=250, pvs=[dict(line="e2e4", **value)])
    return json.dumps(dict(fen=chess.STARTING_FEN, evals=[ev]))


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "boards.npz"
        self.rows, _ = build([lesson(cp=0)], supervised=True)

    def test_malformed_scores_do_not_claim_a_family(self):
        lines = [lesson(cp=True), lesson(cp=np.inf), lesson(mate=0),
                 lesson(cp=5, mate=2), lesson(mate=np.nan), lesson(cp=0)]
        rows, stats = build(lines, supervised=True)
        self.assertEqual(stats["malformed"], 5)
        self.assertEqual(rows["score"].max(), .5)

    def test_label_bounds_padding_and_cross_shard_overlap(self):
        np.savez(self.path, **self.rows)
        seen = set()
        *_, policy, value = labeled(self.path, seen=seen)
        self.assertEqual(value.item(), .5)
        self.assertEqual(np.asarray(policy).sum(), 1)
        with self.assertRaisesRegex(ValueError, "family"):
            labeled(self.path, seen=seen)
        for index, score in [(0, -.2), (0, -np.inf), (-1, .1), (0, 1.1)]:
            with self.subTest(score=score):
                corrupt = self.rows["score"].copy()
                corrupt[0, index] = score
                np.savez(self.path, **dict(self.rows, score=corrupt))
                with self.assertRaises(ValueError):
                    labeled(self.path)

    def test_peer_rejects_scores_and_bad_indices(self):
        np.savez(self.path, **self.rows)
        with self.assertRaises(ValueError):
            _load(self.path, None)
        self.rows.pop("score")
        self.rows["aux"][0, 0] = 16
        np.savez(self.path, **self.rows)
        with self.assertRaises(ValueError):
            _load(self.path, None)

    def test_rule_labels_bind_to_their_board(self):
        row = {k: v[0] for k, v in self.rows.items()}
        args = row["fen"], row["m"][:row["count"]], row["x"]
        with self.assertRaisesRegex(ValueError, "FEN"):
            label((*args, [0, 0]))
        check, win, bad = label((*args, row["aux"]))
        legal = np.arange(80)[None, :] < row["count"]
        labels = self.path.with_name("labels.npz")
        np.savez(self.path, **self.rows)
        fields = dict(check=check[None], win=win[None], bad=bad[None],
                      use=[False], source_sha256=digest(self.path))
        np.savez(labels, **fields)
        read_labels(self.path, labels, legal)
        fields["use"] = [True]
        np.savez(labels, **fields)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            read_labels(self.path, labels, legal)
        with self.assertRaisesRegex(ValueError, "another data archive"):
            read_labels(labels, labels, legal)
