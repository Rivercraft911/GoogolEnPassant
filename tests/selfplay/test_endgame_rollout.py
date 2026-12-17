import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import chess

from benchmarks.selfplay.endgame import EndgameChoice
from benchmarks.selfplay.endgame_rollout import EndgameRollout


DRAW = "8/6K1/8/8/8/8/p3N3/3k4 w - - 0 1"
WIN = "k7/2K5/8/8/4P3/8/8/5Q2 w - - 0 1"


class EndgameRolloutTests(unittest.TestCase):
    def roots(self, fen=DRAW, overrides=None, default=-2):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(folder) / "start.jsonl"
        scores = {m.uci(): default for m in chess.Board(fen).legal_moves}
        scores.update(overrides or {"e2c3": 0})
        data = json.dumps(dict(fen=fen, wdl=max(scores.values()), actions=scores)).encode()
        path.write_bytes(data)
        return EndgameChoice(path, sha256=hashlib.sha256(data).hexdigest(), seed=1)

    def test_delayed_reward_and_reply_order(self):
        for seed, reply in [(4901, "d1c1"), (4902, "d1e1")]:
            env = EndgameRollout(self.roots(), lambda b: 0, reply_seed=seed)
            start = env.reset()
            obs, reward = env.step("e2c3")
            self.assertIsNone(reward)
            self.assertIsNone(env.reason)
            self.assertEqual(env.reply, reply)
            board = chess.Board(start.fen)
            board.push_uci("e2c3")
            board.push_uci(reply)
            self.assertEqual(obs.fen, board.fen())
            self.assertEqual(set(obs.actions), {m.uci() for m in board.legal_moves})
            self.assertEqual(env.step("c3a2"), (None, 1.0))
            self.assertEqual(env.reason, "terminal")
            self.assertIsNone(env.reply)

    def test_loss_on_second_turn_and_boundaries(self):
        def probe(board):
            return 2 if len(board.move_stack) == 3 else 0

        env = EndgameRollout(self.roots(), probe, turns=2)
        with self.assertRaises(RuntimeError):
            env.step("e2c3")
        env.reset()
        for uci in ("0000", "a2a1q", "bad"):
            with self.assertRaises(ValueError):
                env.step(uci)
        env.step("e2c3")
        with self.assertRaises(RuntimeError):
            env.reset()
        self.assertEqual(env.step("g7f6"), (None, 0.0))
        self.assertEqual(env.reason, "drop")
        with self.assertRaises(RuntimeError):
            env.step("g7h8")
        env.reset()
        self.assertIsNone(env.reason)

    def test_mate_and_stalemate_take_priority_over_horizon(self):
        def probe(board):
            if not board.move_stack:
                return 2
            return 0 if board.is_stalemate() else -2

        env = EndgameRollout(self.roots(WIN, {"f1f2": 0, "f1g1": 0}, 2), probe, turns=1)
        for move, reward, reason in [
            ("f1a6", 1., "terminal"), ("f1f2", 0., "drop"), ("f1f8", 1., "horizon")
        ]:
            env.reset()
            self.assertEqual(env.step(move), (None, reward))
            self.assertEqual(env.reason, reason)
            self.assertIsNone(env.reply)

    def test_six_solver_turns_without_claiming_repetition(self):
        roots = self.roots(WIN, {"f1f2": 0, "f1g1": 0}, 2)
        env = EndgameRollout(roots, lambda b: 2 if b.turn else -2)
        env.reset()
        for i in range(5):
            obs, reward = env.step("f8f1" if i % 2 else "f1f8")
            self.assertIsNone(reward)
            self.assertEqual(chess.Board(obs.fen).halfmove_clock, 2 * (i + 1))
        self.assertEqual(env.step("f8f1"), (None, 1.0))
        self.assertEqual(env.reason, "horizon")
        self.assertIsNone(env.reply)

    def test_opponent_capture_ends_the_episode(self):
        # Synthetic scores make the capture the only drawing reply.
        def probe(board):
            return 2 if len(board.move_stack) == 2 and board.pawns else 0

        roots = self.roots("6K1/8/8/1n6/8/8/P7/6k1 w - - 0 1", {"a2a3": 0})
        env = EndgameRollout(roots, probe)
        env.reset()
        self.assertEqual(env.step("a2a3"), (None, 1.0))
        self.assertEqual((env.reply, env.reason), ("b5a3", "terminal"))

    def test_replies_include_underpromotions_and_skip_bad_moves(self):
        fen = "8/6K1/8/8/8/8/p2N4/6k1 w - - 0 1"
        for reject_bishop in (False, True):
            def probe(board):
                if reject_bishop and board.move_stack and board.peek().promotion == chess.BISHOP:
                    return 2
                return 1 if board.turn else -1

            env = EndgameRollout(self.roots(fen, {"d2b3": 0}), probe)
            env.reset()
            obs, reward = env.step("d2b3")
            self.assertIsNone(reward)
            self.assertEqual(env.reply == "a2a1b", not reject_bishop)
            self.assertEqual(chess.Board(obs.fen).turn, chess.WHITE)

    def test_invalid_horizon_and_inconsistent_probe(self):
        roots = self.roots()
        for turns in (0, 7, 1.5, True):
            with self.assertRaises(ValueError):
                EndgameRollout(roots, lambda b: 0, turns=turns)
        env = EndgameRollout(roots, lambda b: 0, turns=1)
        env.reset()
        with self.assertRaisesRegex(ValueError, "verified split"):
            env.step("g7f6")
        env = EndgameRollout(self.roots(WIN, {"f1f2": 0}, 2), lambda b: 2 if b.turn else -2)
        env.reset()
        with self.assertRaisesRegex(ValueError, "Terminal outcome"):
            env.step("f1f2")
