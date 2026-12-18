from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import chess.engine

from benchmarks.evaluation import rev2_matches as matches


def first(boards):
    return [next(iter(board.legal_moves)) for board in boards]


class Rev2MatchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.path = self.root / "book.json"
        self.lines = [[a, b] for a in ("e2e4", "b2b3", "c2c3", "a2a4")
                      for b in ("c7c5", "e7e5", "g7g6", "d7d6", "b7b5", "g8f6", "b8c6", "b8a6", "h7h5")][:33]
        matches.save(self.path, self.lines)

    def setup_run(self, seed):
        folder = self.root / str(seed)
        folder.mkdir()
        manifest = dict(openings_sha256=matches.digest(self.path), cap=1, block_size=32,
                        device="cpu", mlx="test", python_chess=chess.__version__, rules="greedy",
                        candidate=dict(seed=seed, weights_sha256=str(seed)), opponent=dict(weights_sha256="fixed"))
        matches.save(folder / "manifest.json", manifest)
        return folder, manifest

    def test_resume_last_block_with_global_indices(self):
        folder, manifest = self.setup_run(1)
        self.assertEqual(matches.book(self.path), self.lines)
        args = (folder, self.lines, manifest, (first, first))
        original = matches.arena.play
        with patch.object(matches.arena, "play", side_effect=[original(args[-1], self.lines[:32], cap=1),
                                                             InterruptedError()]):
            with self.assertRaises(InterruptedError):
                matches.blocks(*args)
        self.assertFalse((folder / "summary.json").exists())
        with patch.object(matches.arena, "play", wraps=original) as played:
            games, report = matches.blocks(*args)
            played.assert_called_once_with(args[-1], self.lines[32:], cap=1)
        self.assertEqual([g["opening"] for g in games[-2:]], [32, 32])
        self.assertEqual(report["incomplete"], 66)
        self.assertIsNone(report["score"])
        self.assertEqual(report["observed_score_bounds"], [0., 1.])
        self.assertEqual(report["paired_bootstrap_95pct"], [0., 1.])
        with self.assertRaisesRegex(ValueError, "Different existing"):
            matches.save(folder / "manifest.json", {**manifest, "cap": 3})
        path = folder / "block-000000.json"
        data = matches.read(path)
        data["manifest_sha256"] = "other"
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Wrong inputs"):
            matches.blocks(*args)

    def test_replay_claim_and_invalid_lines(self):
        starts = ["g1f3 g8f6 f3g1 f6g8 g1f3 g8f6".split()]

        def choose(boards):
            return [b.parse_uci("f3g1") for b in boards]

        games = matches.arena.play((choose, choose), starts, cap=10)
        self.assertEqual(games[0]["reason"], "THREEFOLD_REPETITION")
        matches.replay(games, starts, 10)
        for change in (dict(result="*"), dict(reason="PLY_LIMIT"), dict(candidate_white=False),
                       dict(line=starts[0] + ["d2d7"]), dict(line=starts[0] + ["0000"]),
                       dict(line=starts[0] + ["e2e4"]), dict(line=games[0]["line"] + ["f6g8"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                matches.replay([{**games[0], **change}, games[1]], starts, 10)

    def test_bootstrap_preserves_both_colors_and_all_seeds(self):
        # Across seeds each opening scores half. Within each seed the openings vary.
        runs = []
        for seed in (0, 1):
            rows = []
            for i in range(32):
                for white in (True, False):
                    win = (i % 2 == seed) if i < 16 else white
                    rows.append(dict(candidate_white=white, result="1-0" if win == white else "0-1",
                                     reason="CHECKMATE"))
            runs.append(rows)
        stats = matches.summarize(runs)
        self.assertEqual(stats["paired_bootstrap_95pct"], [.5, .5])
        self.assertEqual((stats["wins"], stats["draws"], stats["losses"]), (64, 0, 64))
        runs[0][0].update(result="*", reason="PLY_LIMIT")
        stats = matches.summarize(runs)
        self.assertEqual(stats["observed_score_bounds"], [63 / 128, .5])
        self.assertIsNone(stats["score"])

    def test_aggregate_rejects_mismatched_book_or_duplicate_run(self):
        folders = []
        for seed in (1, 2):
            folder, manifest = self.setup_run(seed)
            matches.blocks(folder, self.lines, manifest, (first, first))
            folders.append(folder)
        out = self.root / "aggregate"
        stats = matches.aggregate(folders, self.path, out)
        self.assertEqual((stats["runs"], stats["opening_families"], stats["games"]), (2, 33, 132))
        self.assertNotIn("grouped", stats)
        clustered = matches.aggregate(folders, self.path, self.root / "cluster", group_plies=1)
        self.assertLess(clustered["grouped"]["families"], 33)
        self.assertEqual(clustered["grouped"]["plies"], 1)
        self.assertEqual(clustered["grouped"]["paired_bootstrap_95pct"], [0., 1.])
        with self.assertRaisesRegex(ValueError, "prefix"):
            matches.aggregate(folders, self.path, self.root / "short", group_plies=3)
        with self.assertRaisesRegex(ValueError, "Repeated candidate"):
            matches.aggregate(folders * 2, self.path, out)
        self.path.write_text(json.dumps(self.lines[::-1]))
        with self.assertRaisesRegex(ValueError, "Different opening book"):
            matches.aggregate(folders, self.path, out)

    def test_transposition_is_one_opening_family(self):
        self.path.write_text(json.dumps(["e2e4 e7e5 g1f3".split(), "g1f3 e7e5 e2e4".split()]))
        with self.assertRaisesRegex(ValueError, "Repeated opening family"):
            matches.book(self.path)

    def test_stockfish_has_isolated_searches_and_cannot_mix_budgets(self):
        engine = self.root / "engine"
        engine.write_bytes(b"fake")
        book = self.root / "mini.json"
        matches.save(book, [["e2e4", "e7e5"], ["d2d4", "d7d5"]])
        paths = []
        with patch("chess.engine.SimpleEngine.popen_uci") as uci, patch.object(matches, "load") as load:
            sf = uci.return_value.__enter__.return_value
            sf.id = {"name": "Stockfish 19"}
            sf.options["EvalFile"].default = "net"
            sf.play.side_effect = lambda b, *a, **kw: chess.engine.PlayResult(first([b])[0], None)
            for seed, nodes in enumerate((64, 64, 1024)):
                load.return_value = first, dict(seed=seed, weights_sha256=str(seed))
                out = self.root / str(seed)
                r = matches.stockfish(out, engine, book, out, nodes=nodes, cap=2)
                self.assertEqual(r["incomplete"], 4)
                self.assertEqual(r["opponent"]["nodes"], nodes)
                self.assertEqual(r["opponent"]["binary_sha256"], matches.digest(engine))
                paths.append(out)
            calls = sf.play.call_args_list
            self.assertEqual([c.args[1].nodes for c in calls], [64] * 8 + [1024] * 4)
            self.assertEqual(len({c.kwargs["game"] for c in calls}), 12)
            self.assertEqual(sf.configure.call_args.args[0]["Threads"], 1)
            with self.assertRaisesRegex(ValueError, "Different existing"):
                matches.stockfish(out, engine, book, out, nodes=65, cap=2)
            with self.assertRaisesRegex(ValueError, "positive"):
                matches.stockfish(out, engine, book, out, nodes=0)
        self.assertEqual(matches.aggregate(paths[:2], book, self.root / "pool")["games"], 8)
        with self.assertRaisesRegex(ValueError, "Stockfish"):
            matches.aggregate(paths, book, self.root / "mixed")

    def test_only_engine_may_underpromote(self):
        line = "a2a4 h7h5 a4a5 h5h4 a5a6 h4h3 a6b7 h3g2".split()
        games = [dict(opening=0, opening_plies=8, candidate_white=white, result="*", reason="PLY_LIMIT",
                      line=line + [move]) for white, move in [(True, "b7a8q"), (False, "b7a8n")]]
        matches.replay(games, [line], 1, engine_opponent=True)
        with self.assertRaisesRegex(ValueError, "Unexpected move"):
            matches.replay(games, [line], 1)
        games[0]["line"][-1] = "b7a8n"
        with self.assertRaisesRegex(ValueError, "Unexpected move"):
            matches.replay(games, [line], 1, engine_opponent=True)

    def test_early_families_are_resampled_intact(self):
        bounds = [[0., 0.], [1., 1.]] * 32
        groups = [i // 2 for i in range(64)]
        grouped = matches.grouped_interval(bounds, groups)
        self.assertEqual(grouped["paired_bootstrap_95pct"], [.5, .5])
        self.assertEqual(grouped["largest"], 2)
        self.assertLess(matches.grouped_interval(bounds, range(64))["paired_bootstrap_95pct"][0], .5)
        with self.assertRaisesRegex(ValueError, "family"):
            matches.grouped_interval(bounds, groups[:-1])
