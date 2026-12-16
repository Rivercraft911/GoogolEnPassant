from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import chess.pgn
import mlx.core as mx
import numpy as np

from gep.echo import EchoModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import echo_league as league
finally:
    sys.path.pop(0)


class LeagueTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        mx.random.seed(42)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_disjoint_random_and_explicit_starts(self):
        first = league.starts(91231)
        self.assertEqual(len(first), 208)
        path = self.root / "openings.json"
        league.save(path, [dict(uci=[m.uci() for m in b.move_stack]) for b in first])
        self.assertEqual(first, league.starts(91231, path))
        second = league.starts(91232, prior=[path])
        all_starts = first + second
        self.assertEqual(len(set(map(league.family, all_starts))), 416)
        self.assertEqual(len({tuple(b.move_stack[:3]) for b in all_starts}), 416)
        train = {tuple(b.move_stack[:2]) for b in first[:144] + second[:144]}
        test = {tuple(b.move_stack[:2]) for b in first[144:] + second[144:]}
        self.assertEqual(len(test), 128)
        self.assertFalse(train & test)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            league.starts(91232, path, [path])

    def test_exact_echo_readout_and_capped_pgn(self):
        student, anchor = EchoModel(), EchoModel()
        boards = league.openings(1, 91231)
        probe = league.LogReadout(student)
        expected, _ = league.predict(student, boards)
        logits, _ = league.predict(probe, boards)
        np.testing.assert_array_equal(logits, expected)
        self.assertEqual(probe.hidden.shape[-1], 32)
        records = {}
        games = league.rollouts(student, anchor, boards, 91331, cap=2, records=records)
        self.assertEqual(len(games), 2)
        self.assertEqual(games.keys(), records.keys())
        self.assertTrue(all(outcome is None and len(rows) == 1 for outcome, rows in games.values()))
        path = self.root / "pair.pgn"
        league.write_pgn(path, records, ("student", "echo"))
        with path.open() as stream:
            for name in ("echo", "student"):
                game = chess.pgn.read_game(stream)
                self.assertFalse(game.errors)
                self.assertEqual(game.headers["White"], name)
                self.assertEqual(game.headers["Result"], "*")
                self.assertEqual(game.headers["EndReason"], "PLY_LIMIT")
                self.assertEqual(list(game.mainline_moves())[:8], boards[0].move_stack)
            self.assertIsNone(chess.pgn.read_game(stream))

    def test_league_schedule_and_frozen_echo_with_synthetic_returns(self):
        sample = league.openings(208, 77)
        anchor = EchoModel()
        initial = np.asarray(anchor.delta.weight).copy()
        actors, calls, tests = {}, [], []

        def load(path, arch):
            if arch == "echo" and arch in actors:
                student = EchoModel()
                student.update(anchor.parameters())
                return student
            actors[arch] = anchor if arch == "echo" else object()
            return actors[arch]

        def sample_games(student, peer, group, seed, *, cap, records):
            self.assertIsNot(student, peer)
            self.assertEqual(len(group), 16)
            self.assertEqual(group, sample[len(calls) * 16:len(calls) * 16 + 16])
            calls.append((peer, seed))
            p, h = np.array([.5, .5]), np.zeros((2, 32))
            h[0, 0] = 1.
            for i, board in enumerate(group):
                for white in (True, False):
                    records[i, white] = board, "1-0", "CHECKMATE"
            return {k: (1, [(p, h, 0)]) for k in records}

        def holdout(players, boards, cap):
            self.assertIs(players[1], actors["pawn"])
            self.assertEqual(boards, sample[144:])
            tests.append(players[0])
            return {(i, w): (b, "1/2-1/2", "STALEMATE")
                    for i, b in enumerate(boards) for w in (True, False)}

        paths = {name: Path(__file__) for name in league.RIVALS + ("pawn",)}
        dest = self.root / "run"
        with patch("gep.play.load_player", load), patch.object(league, "rollouts", sample_games), \
                patch.object(league, "play", holdout), patch.object(league, "write_pgn"), \
                redirect_stdout(StringIO()):
            report = league.run(paths, sample, 91231, dest)
        self.assertEqual(calls, [(actors[name], 91231 + 100 * (i + 1))
                                 for i, name in enumerate(league.RIVALS * 3)])
        self.assertEqual([r["sampled_turns"] for r in report["train"]], [96] * 3)
        self.assertTrue(all(r["mean_train_kl"] <= .0005 and r["step_norm"] <= .045001
                            for r in report["train"]))
        self.assertIs(tests[0], anchor)
        np.testing.assert_array_equal(initial, anchor.delta.weight)
        self.assertGreater(np.linalg.norm(np.load(dest / "delta.npy")), 0.)
        self.assertFalse(report["promoted"])

    def test_cli_refuses_existing_destination(self):
        args = ["--seed", "91231", "--out", str(self.root)]
        for k in league.RIVALS + ("pawn",):
            args.extend(["--" + k, "unused"])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            league.main(args)
