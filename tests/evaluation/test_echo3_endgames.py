from io import StringIO
import json
import unittest
from unittest.mock import Mock

import chess

from benchmarks.evaluation.echo3_endgames import sample_starts
from gep.board import encode_fen


ROWS = [
    dict(kind="KNvKP", wdl=2, fen="7k/5P2/6K1/8/8/8/8/2n5 w - - 0 1"),
    dict(kind="KNvKP", wdl=0, fen="k7/8/8/8/8/8/P7/K6n w - - 0 1"),
    dict(kind="KBPvK", wdl=2, fen="7k/5P2/6K1/8/8/8/8/2B5 w - - 0 1"),
    dict(kind="KBPvK", wdl=0, fen="8/8/8/8/8/4k3/4P3/KB6 b - - 0 1"),
]


def mirror(fen):
    return chess.Board(fen).transform(chess.flip_horizontal).fen()


def sample(rows, train_x=(), **kwargs):
    positions = Mock()
    positions.open.return_value = StringIO("\n".join(map(json.dumps, rows)))
    scores = {r["fen"]: r["wdl"] for r in ROWS}
    scores.update({mirror(r["fen"]): r["wdl"] for r in ROWS})
    table = Mock()
    table.probe_wdl.side_effect = lambda board: scores[board.fen()]
    return sample_starts(positions, train_x, table, **kwargs)


class EndgameSampleTests(unittest.TestCase):
    def test_balanced_and_repeatable(self):
        rows = ROWS + [dict(r, fen=mirror(r["fen"])) for r in ROWS]
        starts = sample(rows, per_group=1)
        self.assertEqual(starts, sample(rows, per_group=1, seed=6001))
        self.assertEqual(len(starts), 4)
        for row, fen in zip(ROWS, starts):
            self.assertIn(fen, (row["fen"], mirror(row["fen"])))

    def test_duplicates_cannot_fill_a_group(self):
        with self.assertRaisesRegex(ValueError, "sample size"):
            sample(ROWS * 2, per_group=2)

    def test_second_panel_excludes_reflections(self):
        rows = ROWS + [dict(r, fen=mirror(r["fen"])) for r in ROWS]
        with self.assertRaisesRegex(ValueError, "sample size"):
            sample(rows, per_group=1, exclude=[ROWS[0]["fen"]])

    def test_mislabeled_position(self):
        rows = [dict(r, wdl=2 - r["wdl"]) for r in ROWS]
        with self.assertRaisesRegex(ValueError, "incorrect label"):
            sample(rows, per_group=1)

    def test_mirrored_training_overlap(self):
        train = [encode_fen(mirror(ROWS[0]["fen"]))[0]]
        with self.assertRaisesRegex(ValueError, "overlaps"):
            sample(ROWS, train, per_group=1)
