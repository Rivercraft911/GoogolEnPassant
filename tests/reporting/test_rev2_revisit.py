"""A short checkmate on every board exercises the full game aggregation."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess

from benchmarks.reporting import rev2_revisit as revisit


class RevisitGames(unittest.TestCase):
    def test_color_swaps_keep_all_seeds_and_rivals_paired(self):
        self.enterContext(redirect_stdout(StringIO()))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        mate = "e2e4 e7e5 f1c4 b8c6 d1h5 g8f6".split()
        book = root / "book.json"
        revisit.save(book, [mate, ["c2c3", "a7a6"] + mate])
        self.enterContext(patch.object(revisit, "opening_book", return_value=(book, revisit.digest(book), [1, 2])))
        self.enterContext(patch.object(revisit.matches, "DRAWS", 500))
        rivals = {}
        for name in ("pawn", "l1"):
            (root / name).write_text(name)
            rivals[name] = (name, revisit.digest(root / name))
        self.enterContext(patch.dict(revisit.RIVALS, rivals))

        def player(path):
            def play(boards):
                return [chess.Move.from_uci("h5f7") for _ in boards]

            if path.name in rivals:
                return play, dict(weights_sha256=rivals[path.name][1])
            return play, dict(weights_sha256=str(path.parent), seed=int(path.parent.name))

        self.enterContext(patch.object(revisit.matches, "load", player))
        people = {arm: [root / arm / str(s) for s in revisit.SEEDS] for arm in ("fresh", "repeat")}
        report = revisit.games(root, root, people, lambda: None)
        self.assertEqual(len(report["scores"]), 5)
        for result in report["scores"].values():
            self.assertEqual(result["games"], 12)
            self.assertEqual(result["by_seed"], [[.5, .5]] * 3)
        for delta in report["fresh_minus_repeat"].values():
            self.assertEqual(delta["bounds"], [0., 0.])
        self.assertEqual(report, revisit.games(root, root, people, lambda: None))
