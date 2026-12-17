import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import chess

from benchmarks.selfplay.endgame import EndgameChoice


class EndgameTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder) / "boards.jsonl"
        self.rows = []
        board = chess.Board.empty()
        for square, symbol in [(chess.D4, "K"), (chess.E3, "P"), (chess.B7, "k"), (chess.C7, "p")]:
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
        for pos in (board, board.mirror()):
            # Synthetic rewards for checking the interface, independent of chess strength.
            scores = {m.uci(): [-2, 0, 2][i % 3] for i, m in enumerate(pos.legal_moves)}
            self.rows.append(dict(fen=pos.fen(), actions=scores, wdl=2))

    def make_env(self, digest=None):
        data = "".join(json.dumps(row) + "\n" for row in self.rows).encode()
        self.path.write_bytes(data)
        return EndgameChoice(self.path, sha256=digest or hashlib.sha256(data).hexdigest(), seed=13)

    def test_reproducible_epochs_and_rewards(self):
        a, b = self.make_env(), self.make_env()
        for _ in range(2):
            fens = set()
            for i in range(len(a)):
                obs = a.reset()
                self.assertEqual(obs, b.reset())
                self.assertFalse(hasattr(obs, "wdl"))
                fens.add(obs.fen)
                self.assertEqual(a.step(obs.actions[i]), i * 0.5)
                self.assertEqual(b.step(obs.actions[2]), 1.)
            self.assertEqual(len(fens), 2)

    def test_episode_boundaries(self):
        env = self.make_env()
        with self.assertRaises(RuntimeError):
            env.step("a1a2")
        obs = env.reset()
        with self.assertRaises(RuntimeError):
            env.reset()
        with self.assertRaises(ValueError):
            env.step("0000")
        env.step(obs.actions[0])
        with self.assertRaises(RuntimeError):
            env.step(obs.actions[0])

    def test_reject_wrong_hash_or_incomplete_labels(self):
        with self.assertRaises(ValueError):
            self.make_env("bad")
        for row in self.rows:
            row["actions"].popitem()
        with self.assertRaises(ValueError):
            self.make_env().reset()
