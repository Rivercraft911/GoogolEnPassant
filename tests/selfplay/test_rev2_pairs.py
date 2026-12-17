import json
from pathlib import Path
import tempfile
import unittest

import chess
import numpy as np

from benchmarks.selfplay import rev2_pairs as pairs
from benchmarks.data.game_split import _placement
from gep.board import encode_fen


def captures(data):
    targets = np.take_along_axis(data["x"], data["m"][:, :, 1], axis=1)
    return 12. * (targets > 6), np.full(len(targets), .4)


def first(data):
    return np.zeros_like(data["legal"], dtype=float), np.full(len(data["x"]), .9)


def root(board):
    return pairs.Root(0, board, None, None)


class PairTests(unittest.TestCase):
    def test_replay_draws_horizons_and_slots(self):
        data, games, _ = pairs.generate(dict(book=captures, blunder=captures), 2, 22, 8, set())
        self.assertEqual(data["scores"].shape, (2, 2, 2, 3))
        self.assertEqual(len({_placement(x) for x in data["opening_x"]}), 2)
        self.assertEqual(len(set(data["game"])), 2)
        self.assertEqual(data["endgame"].sum(), 1)
        for i, game in enumerate(games):
            board = chess.Board()
            for ply, uci in enumerate(game["root"], 1):
                board.push_uci(uci)
                if ply in (4, 10):
                    name = "prefix_x" if ply == 4 else "opening_x"
                    np.testing.assert_array_equal(data[name][i], encode_fen(board.fen())[0])
            self.assertTrue(game["fallback"])
            self.assertEqual(len(set(game["moves"])), 2)
            self.assertEqual(data["endgame"][i], board.occupied.bit_count() <= 12)
            support = pairs.inputs([board])[1][0]
            for a, r in np.ndindex(2, 2):
                slot = data["indices"][i, a]
                line = game["branches"][a][r]
                self.assertEqual(line["moves"][0], game["moves"][a])
                self.assertEqual(line["moves"][0], support[slot][1].uci())
                self.assertTrue(data["legal"][i, slot])
                np.testing.assert_array_equal(data["m"][i, slot], divmod(support[slot][0], 64))
                draws = np.random.default_rng([22, game["game"], 3 + r])
                child = board.copy()
                for ply, uci in enumerate(line["moves"]):
                    self.assertIsNone(child.outcome(claim_draw=True))
                    if ply:
                        # The stream depends only on source, rival and ply.
                        batch, rows = pairs.inputs([child])
                        logits, _ = captures(batch)
                        cdf = np.exp(logits[0] / .65).cumsum()
                        pick = np.searchsorted(cdf, draws.random() * cdf[-1])
                        self.assertEqual(rows[0][pick][1].uci(), uci)
                    move = child.push_uci(uci)
                    self.assertIn(move.promotion, (None, chess.QUEEN))
                end = child.outcome(claim_draw=True)
                self.assertEqual(line["result"], end.result())
                self.assertEqual(line["reason"], end.termination.name)
                score = .5 if end.winner is None else float(end.winner == board.turn)
                expected = [.4 if len(line["moves"]) > h else score for h in (2, 8)] + [score]
                np.testing.assert_allclose(data["scores"][i, a, r], expected)

    def test_disagreement_and_queen_only(self):
        board = chess.Board("4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1")
        moves, same = pairs.proposals(dict(blunder=captures, book=first), [root(board)], 61)
        self.assertFalse(same[0])
        self.assertEqual(set(moves[0]), {next(iter(board.legal_moves)), chess.Move.from_uci("b2a1q")})
        self.assertEqual(len(pairs.inputs([board])[1][0]), board.legal_moves.count() - 6)

    def test_terminal_points_and_whole_pair_censoring(self):
        board = chess.Board("8/8/8/8/8/2q5/5k2/7K b - - 0 1")
        moves = [[board.parse_uci(uci) for uci in ("c3h8", "c3h3")]]
        scores, _, rejected = pairs.continuations({}, [root(board)], moves, 11, 8, set(), cap=1)
        self.assertFalse(rejected)
        np.testing.assert_array_equal(scores, np.ones_like(scores))
        child = board.copy()
        child.push(moves[0][0])
        blocked = {pairs.placement(child)}
        _, _, rejected = pairs.continuations({}, [root(board)], moves, 11, 8, blocked, cap=1)
        self.assertEqual(rejected, {0: "excluded_branch"})
        moves[0][1] = board.parse_uci("c3d3")
        _, _, rejected = pairs.continuations({}, [root(board)], moves, 11, 8, set(), cap=1)
        self.assertEqual(rejected, {0: "branch_cap"})

    def test_separate_actor_plays_the_source_side_only(self):
        board = chess.Board()
        moves = [[board.parse_uci(uci) for uci in ("e2e4", "d2d4")]]
        counts = []

        def actor(data):
            counts.append(len(data["x"]))
            return first(data)

        players = dict(book=captures, blunder=captures, student=actor)
        args = (players, [root(board)], moves, 11, 8, set())
        old = pairs.continuations(*args, cap=3)[0]
        self.assertEqual(counts, [])
        new = pairs.continuations(*args, cap=3, actor="student")[0]
        self.assertEqual(counts, [4])
        np.testing.assert_allclose(old[..., 0], .4)
        np.testing.assert_allclose(new[..., 0], .9)

    def test_draw_claim_keeps_history(self):
        board = chess.Board()
        for uci in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6".split():
            board.push_uci(uci)
        moves = [[board.parse_uci(uci) for uci in ("f3g1", "d2d4")]]
        scores, lines, _ = pairs.continuations({}, [root(board)], moves, 11, 8, set(), cap=1)
        self.assertEqual(lines[0][0][0]["reason"], "THREEFOLD_REPETITION")
        self.assertTrue((scores[0, 0] == .5).all())

    def test_holdout_and_prior_archives(self):
        line = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7".split()
        board = chess.Board()
        with tempfile.TemporaryDirectory() as folder:
            book = Path(folder) / "book.json"
            book.write_text(json.dumps([dict(uci=line)]))
            blocked = pairs.exclusions([], [book])
            for ply, uci in enumerate(line, 1):
                board.push_uci(uci)
                if ply in (4, 10):
                    self.assertIn(pairs.placement(board), blocked)
            archive = Path(folder) / "pairs.npz"
            x = encode_fen(board.fen())[0].reshape(8, 8)
            prefix = chess.Board()
            prefix.push_uci("b2b4")
            np.savez(archive, x=x[:, ::-1].reshape(1, 64),
                     prefix_x=encode_fen(prefix.fen())[0][None])
            blocked = pairs.exclusions([archive], [])
            self.assertIn(pairs.placement(board), blocked)
            self.assertIn(pairs.placement(prefix), blocked)
