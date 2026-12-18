"""Two synthetic boards and an in-process stand-in for the UCI stream."""
from contextlib import nullcontext, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import chess
import chess.engine
import numpy as np

from benchmarks.evaluation import rev2_quality as q
from benchmarks.evaluation.rev2_matches import digest, save
from gep.board import encode_fen


class Engine:
    id = {"name": "Stockfish 19"}

    def __init__(self):
        self.calls = []

    def configure(self, options):
        self.options = options

    def analysis(self, board, limit, *, game, root_moves):
        self.calls.append((board, limit, game, root_moves))
        wdl = chess.engine.PovWdl(chess.engine.Wdl(300, 200, 500), chess.WHITE)
        noisy = chess.engine.PovWdl(chess.engine.Wdl(1000, 0, 0), chess.WHITE)
        exact = dict(pv=root_moves, wdl=wdl, depth=12, nodes=4010)
        return nullcontext([dict(exact, wdl=noisy, nodes=60), exact,
                            dict(exact, wdl=noisy, nodes=4095, lowerbound=True),
                            dict(exact, wdl=noisy, nodes=4097, upperbound=True)])


def guard():
    pass


class MoveQuality(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = self.work / "cache"
        self.cache.mkdir()
        binary = self.work / "v18/teacher/stockfish/stockfish-macos-universal"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"fake")
        self.engine = Engine()
        self.uci = self.enterContext(patch("chess.engine.SimpleEngine.popen_uci",
                                           side_effect=lambda *a, **kw: nullcontext(self.engine)))
        self.enterContext(patch.object(q, "STOCKFISH", digest(binary)))
        self.enterContext(patch.object(q, "BOARDS", 2))
        self.enterContext(patch.object(q, "BOOTSTRAP", dict(samples=200, seed=59)))
        fens = [chess.STARTING_FEN, "4k3/8/8/8/8/8/1R6/4K3 w - - 0 1"]
        source = np.array([125, 400], dtype="<i8")
        moves = np.zeros((2, 80, 2), dtype=np.uint8)
        counts, xs, aux = [], [], []
        for i, fen in enumerate(fens):
            x, c, e, _ = encode_fen(fen)
            xs.append(x)
            aux.append([c, e])
            legal = [(m.from_square, m.to_square) for m in chess.Board(fen).legal_moves]
            moves[i, :len(legal)] = legal
            counts.append(len(legal))
        scores = np.full((2, 80), -1.)
        scores[:, 0] = 1.
        dev = self.work / q.DEV
        dev.parent.mkdir(parents=True)
        np.savez(dev, x=xs, aux=aux, m=moves, count=counts, source_row=source,
                 fen=[s.encode() for s in fens], score=scores)
        self.enterContext(patch.dict(q.PROTECTED, {q.DEV: digest(dev)}))
        manifest = dev.parent / "manifest.json"
        save(manifest, dict(version="V59", python_chess=chess.__version__, dev=dict(sha256=digest(dev), rows=2),
                            selection_sha256=hashlib.sha256(source.tobytes()).hexdigest()))
        self.enterContext(patch.object(q, "MANIFEST", digest(manifest)))
        self.data, self.boards = q.panel(self.work, guard)
        self.keys = {(i, legal[0]) for i, (_, legal) in enumerate(self.boards)}

    def scores(self, **kw):
        return q.scores(self.work, self.cache, self.boards, self.keys, guard, **kw)

    def test_unflagged_root_and_black_mover(self):
        root = chess.Board()
        root.push_uci("e2e4")
        row = q.query(self.engine, root.fen(), "e7e5")
        self.assertEqual(row, dict(wdl=[500, 200, 300], points2000=1200, depth=12, nodes=4010, last_nodes=4097))
        board, limit, _, forced = self.engine.calls[0]
        self.assertEqual(board.fen(), root.fen())
        self.assertEqual(limit.nodes, 4096)
        self.assertEqual(forced, [chess.Move.from_uci("e7e5")])
        with patch.object(self.engine, "analysis", return_value=nullcontext([{"nodes": 4096}])):
            with self.assertRaisesRegex(ValueError, "exact"):
                q.query(self.engine, root.fen(), "e7e5")
        for invalid in (dict(wdl=[501, 200, 300]), dict(nodes=0), dict(points2000=True)):
            with self.assertRaisesRegex(ValueError, "WDL"):
                q.validate(dict(row, **invalid))

    def test_shared_cache_and_corruption(self):
        cold = self.scores(workers=2)
        self.assertEqual(list(cold[0].values()), [800, 800])
        self.assertEqual(self.uci.call_count, 2)
        self.assertEqual(self.engine.options, {"Threads": 1, "Hash": 1, "UCI_ShowWDL": True})
        self.assertIsNot(self.engine.calls[0][2], self.engine.calls[1][2])
        self.assertEqual(self.scores(), cold)
        self.assertEqual(self.uci.call_count, 2)
        self.keys.add((1, self.boards[1][1][1]))
        self.assertEqual(self.scores()[1]["unique_queries"], 3)
        self.assertEqual(len(self.engine.calls), 3)
        with patch.object(q, "NODES", 4095), self.assertRaisesRegex(ValueError, "protocol"):
            self.scores()
        db = sqlite3.connect(self.cache / "moves.sqlite3")
        with db:
            db.execute("UPDATE grades SET seal='changed'")
        db.close()
        with self.assertRaisesRegex(ValueError, "cached"):
            self.scores()

    def test_only_matching_historical_queries_skip_the_engine(self):
        path = self.work / "v59/engine59.scores.jsonl"
        fen, moves = self.boards[1]
        row = dict(dev_row=1, fen=fen, uci=moves[0], engine_sha256=q.STOCKFISH, limit=4096,
                   dev_sha256=q.PROTECTED[q.DEV], **q.query(Engine(), fen, moves[0]))
        path.write_text(json.dumps(row) + "\n")
        with patch.object(q, "PRIOR", digest(path)):
            result = self.scores(reuse_v59=True)
            self.assertEqual(result[1]["prior_queries"], 1)
            self.assertEqual(len(self.engine.calls), 1)
            self.assertEqual(self.scores(reuse_v59=True), result)
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                self.scores(reuse_v59=True)

    def test_interrupt_resumes_after_last_transaction(self):
        keys = {(i, move) for i, (_, moves) in enumerate(self.boards) for move in moves}

        def stop():
            if len(self.engine.calls) == 32:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            q.scores(self.work, self.cache, self.boards, keys, stop)
        result, _ = q.scores(self.work, self.cache, self.boards, keys, guard)
        self.assertEqual(len(self.engine.calls), len(keys))
        self.assertEqual(set(result), keys)

    def test_exact_thresholds_and_oracle(self):
        a = np.array([[1000, 1100, 1099, 900, 901], [1000] * 5])
        b = np.full(5, 1000)
        report = q.relative(a, b, a == b)
        self.assertEqual(report["improves_5pp"], [1, 0])
        self.assertEqual(report["loses_5pp"], [1, 0])
        self.assertEqual(report["agreement"], [1, 5])
        self.assertAlmostEqual(report["change"], 0.)
        self.assertAlmostEqual(report["best_of_two"], .5 + 199/20000)
        self.assertAlmostEqual(report["oracle_gain_vs_student"], 199/20000)
        with self.assertRaisesRegex(ValueError, "Identical"):
            q.relative(a, b, np.ones_like(a, bool))

    def test_every_board_including_unscored_choices_and_late_subset(self):
        weights = self.work / "v23/kilroy/weights.safetensors"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"stub")
        self.enterContext(patch.object(q.matches, "L1", digest(weights)))

        def player(boards):
            return [next(iter(b.legal_moves)) for b in boards]

        model = player, dict(weights_sha256=digest(weights))
        loader = self.enterContext(patch.object(q.matches, "load", return_value=model))
        players = {}
        for arm, slots in (("archive", [1, 0]), ("candidate", [0, 2])):
            folder = self.work / arm
            folder.mkdir()
            path = folder / "predictions.npz"
            np.savez(path, pred=slots, hit=np.array(slots) == 0)
            players[arm] = (folder, dict(predictions_sha256=digest(path), dev=dict(unscored=1)))
        result = q.run(self.work, self.cache, {1: players}, guard)
        self.assertEqual(result["unique_queries"], 4)
        self.assertEqual(result["late"]["candidate_vs_l1"]["agreement"], [0])
        self.assertEqual(result["all"]["candidate_vs_archive"]["cases"], 2)
        self.assertEqual(result["late"]["candidate_vs_archive"]["cases"], 1)
        self.assertEqual(q.run(self.work, self.cache, {1: players}, guard), result)
        loader.assert_called_once()
        self.assertEqual(len(self.engine.calls), 4)
        np.savez(path, pred=[1, -1], hit=[False, False])
        with self.assertRaisesRegex(ValueError, "development move"):
            q.choices(folder, dict(predictions_sha256=digest(path)), self.data)
