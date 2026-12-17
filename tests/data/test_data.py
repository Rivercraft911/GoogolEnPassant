import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import numpy as np

from gep.data.prepare import build, family, main


EP = "7k/8/8/3pP3/8/8/8/K7 w - d6"
FORCED = "7k/8/6K1/8/8/8/P7/8 b - -"
PROMOTION = "7k/P7/8/8/8/8/8/K7 w - -"


def search(*pvs, depth=18, knodes=250):
    return dict(depth=depth, knodes=knodes, pvs=list(pvs))


def example(fen, *evals):
    return json.dumps(dict(fen=fen, evals=list(evals)))


class DataTests(unittest.TestCase):
    def test_search_selection_and_black_scores(self):
        board = chess.Board()
        board.push_uci("e2e4")
        a = dict(line="e7e5", cp=100)
        b = dict(line="c7c5", mate=-3)
        c = dict(line="d7d5", mate=2)
        row = example(board.fen(), search(a, b, c, depth=17, knodes=500),
                      search(c, knodes=999), search(a, c), search(a, b, knodes=251))
        data, _ = build([row], supervised=True)
        self.assertEqual(data["score"].dtype, np.float32)
        self.assertEqual(data["count"].tolist(), [20])
        self.assertEqual(data["aux"].tolist(), [[15, 0]])
        expected = np.full(80, -1, np.float32)
        for i, move in enumerate(board.legal_moves):
            self.assertEqual(data["m"][0, i].tolist(),
                             [move.from_square ^ 56, move.to_square ^ 56])
            if move.uci() == "e7e5":
                expected[i] = 1 - 1 / (1 + np.exp(-0.368208))
            if move.uci() == "c7c5":
                expected[i] = 1
        np.testing.assert_array_equal(data["score"][0], expected)

    def test_filters_and_five_variation_limit(self):
        a = dict(line="e5d6", cp=0)
        pvs = [dict(line=m.uci(), cp=0) for m in list(chess.Board().legal_moves)[:6]]
        lines = [
            example(EP, search(a), search(a, depth=19, knodes=249)),
            example(EP, search(a, depth=17)),
            example(EP, search(a, a)),
            example(EP, search(dict(line="e5e7", cp=20))),
            example(FORCED, search(dict(line="h8g8", cp=1))),
            example(PROMOTION, search(dict(line="a7a8q", mate=1))),
            example(chess.STARTING_FEN, search(*pvs)),
        ]
        data, stats = build(lines, supervised=True)
        self.assertEqual(stats["low_search"], 2)
        self.assertEqual(stats["kept"], 1)
        self.assertEqual(data["fen"].tolist(), [chess.STARTING_FEN.encode()])
        self.assertEqual((data["score"] == 0.5).sum(), 5)

    def test_families(self):
        board = chess.Board(EP)
        lines = [EP, EP.replace("d6", "-"), board.mirror().fen(),
                 board.transform(chess.flip_horizontal).fen()]
        data, stats = build(lines, supervised=False)
        self.assertEqual(stats["excluded_or_duplicate"], 3)
        self.assertEqual(data["aux"].tolist(), [[0, 4]])
        x = data["x"][0]
        reflected = x.reshape(8, 8)[:, ::-1].flatten()
        self.assertNotEqual(family(x, 1), family(reflected, 1))
        self.assertNotEqual(family(x, 1), family(x, 2))

    def test_peer_cli_excludes_earlier_boards_without_parsing_labels(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            base = Path(tmp)
            source, earlier = base / "raw.jsonl", base / "scored.npz"
            fens, peers = base / "in.fen", base / "out.npz"
            source.write_text(example(EP, search(dict(line="e5d6", cp=0))))
            main(["supervised", str(source), str(earlier)])
            fens.write_text("\n".join([EP, PROMOTION, FORCED, chess.STARTING_FEN]))
            with patch("gep.data.prepare.json.loads", side_effect=AssertionError):
                main(["peer", str(fens), str(peers), "--exclude", str(earlier), "--limit", "1"])
            with np.load(peers, allow_pickle=False) as data:
                self.assertEqual(set(data.files), {"x", "aux", "count", "m", "fen"})
                self.assertEqual(data["fen"].tolist(), [FORCED.encode()])
                self.assertEqual(data["count"].tolist(), [1])
                self.assertEqual(data["m"].shape, (1, 80, 2))
                self.assertEqual(data["m"][0, 0].tolist(), [7, 6])
                self.assertFalse(data["m"][0, 1:].any())
