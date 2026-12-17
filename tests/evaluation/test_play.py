import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import chess
import mlx.core as mx

from gep.models.latent import DualHead
from gep.models.backbone import ReplyModel
from gep.training.peer import PeerHead
from gep.play import load_player, main


class PlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        with mx.stream(mx.cpu):
            for name, model in (("base", ReplyModel()), ("peer", PeerHead()), ("dual", DualHead())):
                path = str(Path(tmp.name) / f"{name}.safetensors")
                model.save_weights(path)
                setattr(cls, name, path)

    def output(self, *args):
        with mx.stream(mx.cpu), contextlib.redirect_stdout(io.StringIO()) as out:
            main(["--base", self.base, *args])
        return out.getvalue().splitlines()[1:]

    def test_normalized_before_top_and_zero_peer_parity(self):
        lines = self.output("--top", "30")
        board = chess.Board()
        self.assertEqual({line.split()[0] for line in lines}, {m.uci() for m in board.legal_moves})
        probs = [float(line.split()[-1]) for line in lines]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertAlmostEqual(sum(probs), 1, delta=1e-5)
        self.assertEqual(self.output("--peer", self.peer), lines[:5])

    def test_black_forced_move_with_dual(self):
        lines = self.output("--dual", self.dual, "--threshold", "0",
                            "--fen", "7k/8/6K1/8/8/8/P7/8 b - -")
        self.assertEqual([line.split() for line in lines], [["h8g8", "Kg8", "1.000000"]])

    def test_bad_options(self):
        for options in (dict(dual=self.dual), dict(threshold=0), dict(dual=self.dual, threshold=float("nan")),
                        dict(peer=self.peer, dual=self.dual, threshold=0)):
            with self.assertRaises(ValueError):
                load_player(self.base, **options)

    def test_position_errors(self):
        for fen, reason in (("bad fen", "Invalid FEN"), ("8/8/8/8/8/8/8/8 w - -", "Invalid"),
                            ("7k/6Q1/6K1/8/8/8/8/8 b - -", "checkmate"),
                            ("7k/8/6K1/8/8/8/8/8 b - -", "insufficient material")):
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                self.output("--fen", fen)
            self.assertIn(reason, err.getvalue())
