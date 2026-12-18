from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import numpy as np

from benchmarks.data import rev2_extra as extra
from benchmarks.data.rev2_openings import placement, views
from benchmarks.data.rev2_sprint import keys
from benchmarks.evaluation.rev2_matches import digest, save
from tests.data.test_rev2_suites import SPANISH, line


SPANISH_14 = line(SPANISH + " 6. Re1 b5 7. Bb3 d6")


def scores(a, b):
    return [dict(cp=a), dict(cp=b)]


class ExtraBookTests(unittest.TestCase):
    def test_fresh_randomness_with_cached_first_four_moves(self):
        def flat_policy(model, boards):
            return np.zeros((len(boards), 4096)), [b.turn == chess.BLACK for b in boards]

        cache = {}
        with patch.object(extra, "predict", side_effect=flat_policy) as policy:
            seq = extra.first_four(None, np.random.default_rng(91), cache)
            self.assertGreater(len(set(seq)), 1)
            self.assertEqual(policy.call_count, 4)
            self.assertEqual(extra.first_four(None, np.random.default_rng(91), cache), seq)
            self.assertEqual(policy.call_count, 4)
            changed = extra.first_four(None, np.random.default_rng(92), cache)
            self.assertNotEqual(changed, seq)
            for moves in changed:
                board = chess.Board()
                for move in moves:
                    self.assertIn(move, board.legal_moves)
                    board.push(move)

    def test_cycles_transpositions_and_all_three_exclusions(self):
        family = extra.fresh(SPANISH_14, set())
        self.assertEqual(family, set(keys(SPANISH_14)))
        for key in family:
            self.assertIsNone(extra.fresh(SPANISH_14, {key}))
        same_prefix = line("1. Nf3 Nc6 2. e4 e5 3. Bc4 Bc5 4. c3 Nf6 5. d4 exd4 6. cxd4 Bb4+ 7. Nc3 d6")
        self.assertIsNone(extra.fresh(same_prefix, family))
        cycle = "g1f3 b8c6 f3g1 c6b8".split() + SPANISH_14[:10]
        self.assertIsNone(extra.fresh(cycle, set()))
        with self.assertRaisesRegex(ValueError, "length"):
            extra.fresh(SPANISH_14[:-1], set())

    def test_forecast_excludes_both_opponents_at_each_proposal(self):
        game = dict(root=SPANISH_14, branches=[
            [dict(moves=["c2c3", "e8g8"]), dict(moves=["c2c3", "c6a5"])],
            [dict(moves=["a2a4", "e8g8"]), dict(moves=["a2a4", "b5b4"])],
        ])
        seen = set(extra.forecast_keys(game))
        self.assertEqual(len(seen), 9)
        self.assertTrue(set(keys(SPANISH_14)) <= seen)
        board = chess.Board()
        for move in SPANISH_14 + ["a2a4", "b5b4"]:
            board.push_uci(move)
        self.assertIn(placement(board.mirror()), seen)

    def test_training_scan_includes_reflected_branch_and_reversed_start(self):
        prefix, branch, root = keys(SPANISH_14)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            folder = work / "v61/data"
            folder.mkdir(parents=True)
            positions = [list(views(branch))[1], list(views(root))[2], prefix]
            shard = folder / "sample.npz"
            np.savez(shard, x=np.frombuffer(b"".join(positions), np.uint8).reshape(-1, 64))
            path = folder / "manifest20.json"
            save(path, dict(shards=[dict(file=shard.name, sha256=digest(shard))]))
            with patch.object(extra, "MANIFEST", digest(path)):
                hits = extra.training_hits(work, [SPANISH_14], lambda: None)
                self.assertEqual(hits, {branch, root})
                shard.write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "digest"):
                    extra.training_hits(work, [SPANISH_14], lambda: None)

    def test_requires_two_bounded_nonmate_scores(self):
        self.assertTrue(extra.accepted(scores(-100, 100)))
        for pair in [(None, 0), (0, None), (101, 0), (0, -101), (True, 0)]:
            self.assertFalse(extra.accepted(scores(*pair)))
        self.assertFalse(extra.accepted([dict(cp=3)]))
        summary = extra.distribution([scores(-100, 100), scores(None, -50)])
        self.assertEqual(summary["16384"]["mates"], 1)
        self.assertEqual(summary["131072"]["abs_cp_percentiles"]["50"], 75)

    def test_resume_keeps_first_qualifying_and_checks_source(self):
        with (tempfile.TemporaryDirectory() as tmp, patch.object(extra, "COUNT", 2),
              patch.object(extra.chess.engine.SimpleEngine, "popen_uci"),
              patch.object(extra, "evaluate", side_effect=[scores(0, 3), scores(-1, 0)]) as grade):
            folder = Path(tmp)
            engine = folder / "engine"
            engine.write_bytes(b"stub")
            save(folder / "block-0000.json", dict(start=0, source="a",
                 scores=[scores(None, 0)] * 15 + [scores(0, 0)]))
            with patch.object(extra, "STOCKFISH", digest(engine)):
                chosen, _, _ = extra.grade(engine, [[]] * 18, folder, "a", lambda: None)
                self.assertEqual(chosen, [15, 16])
                self.assertEqual(grade.call_count, 2)
                with self.assertRaisesRegex(ValueError, "Incorrect"):
                    extra.grade(engine, [[]] * 18, folder, "b", lambda: None)
