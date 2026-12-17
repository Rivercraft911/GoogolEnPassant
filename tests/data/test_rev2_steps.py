import json
from pathlib import Path
import tempfile
import unittest

import chess
import numpy as np

from benchmarks.data import rev2_steps as steps
from benchmarks.selfplay.rev2_pairs import inputs
from gep.board import encode_fen


ROOT = "a2a3 a7a6 b2b3 b7b6 g1f3 g8f6 f3g1 f6g8 a3a4 a6a5".split()
LINES = [
    ["f2f3 e7e5 b1c3 d8h4 g2g3 g8f6 c3b1 f6g8 b1c3 g8f6 c3b1 f6g8",
     "f2f3 e7e5 g2g4 d8h4"],
    ["g2g4 e7e5 f2f3 d8h4", "g2g4 g8f6 g1f3 f6g8 f3g1 g8f6 g1f3 f6g8"],
]


def archive(folder):
    board = chess.Board()
    for ply, uci in enumerate(ROOT, 1):
        board.push_uci(uci)
        if ply == 4:
            prefix = encode_fen(board.fen())[0]
    pairs, (row,) = inputs([board])
    moves = ["f2f3", "g2g4"]
    slots = [[m.uci() for _, m in row].index(uci) for uci in moves]
    pairs.update(game=np.array([101]), endgame=np.array([False]), prefix_x=prefix[None],
                 opening_x=pairs["x"], indices=np.array([slots]), scores=np.zeros((1, 2, 2, 3)))
    branches = [[], []]
    for a, r in np.ndindex(2, 2):
        child = board.copy()
        line = LINES[a][r].split()
        for uci in line:
            child.push_uci(uci)
        end = child.outcome(claim_draw=True)
        branches[a].append(dict(moves=line, result=end.result(), reason=end.termination.name))
        pairs["scores"][0, a, r] = .5 if end.winner is None else 0.
    games = [dict(game=101, root=ROOT, moves=moves, branches=branches)]
    np.savez(folder / "pairs.npz", **pairs)
    (folder / "games.json").write_text(json.dumps(games))
    meta = dict(rows=1, rivals=["book", "blunder"], horizons=[2, 8, "terminal"], cap=320,
                models={"blunder": {"weights_sha256": "a" * 64}}, continuation_temperature=.65, seed=712,
                pairs_sha256=steps.digest(folder / "pairs.npz"),
                games_sha256=steps.digest(folder / "games.json"))
    (folder / "manifest.json").write_text(json.dumps(meta))
    return meta, pairs, games


class StepTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.data / "out"
        self.meta, self.pairs, self.games = archive(self.data)

    def test_actions_before_push_and_same_seat_successor(self):
        report = steps.run(self.data, self.out)
        self.assertEqual(report["steps_sha256"], steps.digest(self.out / "steps.npz"))
        self.assertEqual(report["actor_sha256"], "a" * 64)
        self.assertEqual((report["sample_seed"], report["temperature"], report["cap"]), (712, .65, 320))
        self.assertGreater(report["single_move"], 0)
        with np.load(self.out / "steps.npz") as archive:
            data = dict(archive)
        for key, values in data.items():
            dtype = dict(x=np.uint8, aux=np.uint8, m=np.uint8, legal=bool,
                         score=np.float32, shuffled=np.float32).get(key, np.int32)
            self.assertEqual(values.dtype, dtype)
        expected = [(2, 4, 6, 8, 10), (1, 2, 3), (2,), (1, 2, 3, 4, 5, 6, 7)]
        self.assertEqual(report["rows"], sum(map(len, expected)))
        for branch, plies in enumerate(expected):
            a, r = divmod(branch, 2)
            ids = np.flatnonzero(data["branch"] == branch)
            np.testing.assert_array_equal(data["ply"][ids], plies)
            line = LINES[a][r].split()
            for i, ply in zip(ids, plies, strict=True):
                self.assertEqual(data["game"][i], 101)
                board = chess.Board()
                for uci in ROOT + line[:ply]:
                    board.push_uci(uci)
                state, (row,) = inputs([board])
                for key in ("x", "aux"):
                    np.testing.assert_array_equal(data[key][i], state[key][0])
                legal = data["legal"][i]
                np.testing.assert_array_equal(data["m"][i, legal], state["m"][0])
                self.assertFalse(data["m"][i, ~legal].any())
                self.assertEqual(row[data["played"][i]][1].uci(), line[ply])
                self.assertEqual(data["next"][i], ids[plies.index(ply + 2)] if ply + 2 in plies else -1)
                point = .5 if branch in (0, 3) else float(ply % 2)
                self.assertEqual(data["score"][i], point)
            outcomes = np.where(data["ply"][ids] % 2, 1 - data["shuffled"][ids],
                                data["shuffled"][ids])
            self.assertEqual(len(set(outcomes)), 1)

    def test_shuffle_stays_within_rival_and_material(self):
        late = np.arange(10) % 2 == 1
        points = np.arange(40).reshape(10, 2, 2)
        result = steps.shuffle(points, late)
        np.testing.assert_array_equal(steps.shuffle(points, late), result)
        for r in (0, 1):
            for mask in (late, ~late):
                before, after = points[mask, :, r], result[mask, :, r]
                self.assertFalse(np.array_equal(before, after))
                np.testing.assert_array_equal(np.sort(after.ravel()), np.sort(before.ravel()))

    def test_protected_reflection_aborts_instead_of_dropping_rows(self):
        board = chess.Board()
        for uci in ROOT + ["f2f3", "e7e5"]:
            board.push_uci(uci)
        x = encode_fen(board.fen())[0]
        blocked = self.data / "protected.npz"
        np.savez(blocked, x=x.reshape(8, 8)[:, ::-1].reshape(1, 64))
        with self.assertRaisesRegex(ValueError, "Excluded"):
            steps.run(self.data, self.out, [blocked])
        self.assertFalse(self.out.exists())

    def test_reject_truncation_and_bad_score(self):
        line = self.games[0]["branches"][0][0]["moves"]
        last = line.pop()
        with self.assertRaisesRegex(ValueError, "terminal record"):
            steps.harvest(self.meta, self.pairs, self.games, set(), lambda: None)
        line.append(last)
        self.pairs["scores"][0, 0, 0, -1] = 1.
        with self.assertRaisesRegex(ValueError, "terminal score"):
            steps.harvest(self.meta, self.pairs, self.games, set(), lambda: None)

    def test_stop_and_hash_checks(self):
        with self.assertRaises(SystemExit):
            steps.run(self.data, self.out, stop=[self.data])
        for name in ("games.json", "pairs.npz"):
            path = self.data / name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "Archive changed"):
                steps.run(self.data, self.out)
            path.write_bytes(original)
        self.assertFalse(self.out.exists())
