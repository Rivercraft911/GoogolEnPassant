from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import numpy as np

from benchmarks.data import v64_holdout as hold
from benchmarks.data import v64_holdout_openings as openings
from benchmarks.data import v64_holdout_panels as panels
from benchmarks.data import v64_holdout_scan as scan
from benchmarks.data.rev2_openings import placement
from benchmarks.data.rev2_suites import key_at
from benchmarks.evaluation.rev2_matches import read, save


def fixture(suite, index, line):
    return dict(suite=suite, index=index, line=line.split(), named_plies=4, ten_hit=False)


THEORY = fixture("realistic", 0, "e2e4 e7e5 g1f3 b8c6")
BALANCED = fixture("balanced", 1, "d2d4 d7d5 c2c4 e7e6")
CHAOS = fixture("chaotic", 2, "h2h3 h7h6 a2a4 a7a5")


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.work / "v64/holdout"
        self.out.mkdir(parents=True)

    def test_stops(self):
        for folder in ("v64", "v64/holdout", "v63/control"):
            path = self.work / folder / "STOP"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            with self.assertRaises(InterruptedError):
                openings.guard(self.work)
            path.unlink()
            openings.guard(self.work)

    def test_distinct_opening_families(self):
        rows = [THEORY, BALANCED, CHAOS]
        result = hold.choose_openings(rows, lambda _: True, count=1)
        self.assertEqual(result, {r["suite"]: [r] for r in rows})
        self.assertEqual(len({key_at(g[0]["line"], 4) for g in result.values()}), 3)
        with self.assertRaisesRegex(ValueError, "balanced"):
            hold.choose_openings(rows, lambda i: i != 1, count=1)
        same = dict(BALANCED, line=THEORY["line"] + ["f1b5"])
        with self.assertRaisesRegex(ValueError, "balanced"):
            hold.choose_openings([THEORY, same, CHAOS], lambda _: True, count=1)
        with self.assertRaisesRegex(ValueError, "realistic"):
            hold.choose_openings([THEORY, dict(THEORY, line=THEORY["line"] + ["f1b5"])],
                                 lambda _: True, count=2)

    def test_unequal_sizes_keep_equal_suite_weights(self):
        from benchmarks.reporting.rev2_scale_score import summarize

        rows = [THEORY, BALANCED, CHAOS,
                fixture("realistic", 3, "e2e4 c7c5 g1f3 d7d6"),
                fixture("balanced", 4, "d2d4 g8f6 c2c4 e7e6"),
                fixture("balanced", 5, "g1f3 c7c5 g2g3 b8c6"),
                fixture("balanced", 6, "c2c4 e7e5 b1c3 b8c6"),
                fixture("chaotic", 7, "a2a3 a7a5 f2f3 h7h5"),
                fixture("chaotic", 8, "g2g4 b8a6 b1c3 f7f5")]
        selection = hold.choose_openings(rows, lambda _: True, count=3)
        self.assertEqual([len(selection[s]) for s in openings.SUITE_NAMES], [2, 4, 3])
        families = {name: [(name, i) for i in range(n)]
                    for name, n in zip(openings.SUITE_NAMES, (87, 101, 100), strict=True)}
        values = {k: np.full((2, len(v), 2), float(k == "realistic")) for k, v in families.items()}
        result = summarize(values, families, draws=256)
        self.assertEqual(result["families"], 288)
        np.testing.assert_allclose(result["bounds"], [1/3, 1/3])
        np.testing.assert_allclose(result["ci95"], [1/3, 1/3])

    def test_require_both_node_budgets_and_reject_cycles(self):
        for name, bound in openings.LIMITS.items():
            row = dict(suite=name, scores=[dict(cp=bound), dict(cp=-bound)])
            self.assertTrue(openings.qualifies(row))
            for bad in (None, bound+1, -bound-1, True):
                self.assertFalse(openings.qualifies(dict(row, scores=[dict(cp=0), dict(cp=bad)])))
            self.assertFalse(openings.qualifies(dict(row, scores=row["scores"][:1])))
        self.assertFalse(openings.valid("g1f3 g8f6 f3g1 f6g8".split(), set()))
        self.assertFalse(openings.valid(THEORY["line"], {key_at(THEORY["line"], 4)}))

    def test_mask_encodes_canonical_placements_and_children(self):
        cases = [
            ("4k3/8/8/3pP3/8/8/3N4/4K3 w - d6 0 1", "e5d6"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8"),
            ("4k3/P7/8/8/8/8/8/2R1K3 w - - 0 1", "a7a8n"),
        ]
        records = [dict(fen=fen) for fen, _ in cases]
        data, offset, group = scan.expand(self.work, [[], [], records])
        self.assertEqual(group["endings"], slice(0, len(records)))
        expected = set()
        for i, (fen, uci) in enumerate(cases):
            b = chess.Board(fen)
            all_keys = {row.tobytes() for row in scan.unpack(data[offset[i]:offset[i+1]])}
            self.assertIn(placement(b), all_keys)
            self.assertIn(placement(b.mirror()), all_keys)
            b.push_uci(uci)
            self.assertIn(placement(b), all_keys)
            expected.update(sha256(row).digest() for row in all_keys)
        hold.held_mask(self.out, set(data.tolist()))
        self.assertEqual((self.out / "placements.bin").read_bytes(), b"".join(sorted(expected)))
        with self.assertRaisesRegex(ValueError, "digest"):
            hold.held_mask(self.out, set(data[:1].tolist()))

    def test_puzzles_include_setup_and_every_reference_position(self):
        row = dict(FEN=chess.STARTING_FEN, Moves="e2e4 e7e5 g1f3 b8c6", Rating="1999")
        path = panels.puzzle_path(row)
        self.assertEqual(len(path), 5)
        self.assertEqual(panels.puzzle_stratum(row), (1, "black"))
        self.assertEqual(hold.puzzle_options(row), [])
        data, offset, _ = scan.expand(self.work, [[], [dict(original=row)], []])
        self.assertEqual(offset.tolist(), [0, sum(1 + b.legal_moves.count() for b in path)])
        raw = {x.tobytes() for x in scan.unpack(data)}
        self.assertTrue(all(placement(b) in raw for b in path))
        game = panels.game_id(dict(GameUrl="https://lichess.org/A1b2c3D4/black#38"))
        self.assertEqual(game, "A1b2c3D4")
        with self.assertRaisesRegex(ValueError, "game"):
            panels.game_id(dict(GameUrl="missing"))

    def test_keep_all_mates(self):
        b = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
        expected = []
        for move in list(b.legal_moves):
            b.push(move)
            if b.is_checkmate():
                expected.append(move.uci())
            b.pop()
        self.assertGreaterEqual(len(expected), 1)
        self.assertEqual(hold.mates(b), sorted(expected))
        self.assertFalse(b.move_stack)

    def test_require_an_inferior_move_and_a_quiet_live_root(self):
        class Table:
            def __init__(self, constant=False):
                self.constant = constant

            def probe_wdl(self, board):
                if not board.move_stack:
                    return 2
                return 0 if not self.constant and board.peek().uci() == "a2a3" else -2

        b = chess.Board("7k/7r/8/8/8/8/Q7/K7 w - - 0 1")
        self.assertTrue(panels.eligible(b, Table(), 2))
        self.assertFalse(panels.eligible(b, Table(True), 2))
        self.assertFalse(b.move_stack)
        b.halfmove_clock = 1
        self.assertFalse(panels.eligible(b, Table(), 2))

    def test_any_child_contact_excludes_entire_case(self):
        marks = np.array([False, False, True, False, False, True])
        offsets = np.array([0, 3, 4, 6])
        indices = {"openings": slice(0, 1), "puzzles": slice(1, 3)}
        self.assertEqual(scan.by_case(marks, offsets, indices), {"openings": [True], "puzzles": [False, True]})
        for bad in ([0, 2, 3], [1, 3, 4, 6], [0, 3, 3, 6]):
            with self.assertRaisesRegex(ValueError, "case boundaries"):
                scan.by_case(marks, np.array(bad), indices)

    def test_scan_digests_do_not_replace_archive_receipts(self):
        output = np.zeros(2, "V32"), np.array([0, 1, 2]), {}
        report = dict(fingerprints=scan.signature(*output[:2]), historic=dict(rows=10),
                      scale=dict(rows=180))
        for name in scan.FILES:
            p = self.out / name
            p.parent.mkdir(exist_ok=True)
            save(p, {"lines": []} if name == scan.FILES[0] else [])
        with patch.object(scan, "expand", return_value=output), patch.object(scan, "audit", return_value=report):
            scan.screen(self.work, self.out)
        saved = read(self.out / "screen.json")
        self.assertEqual(saved["selection"], openings.SCALE)
        self.assertEqual(saved["manifest"], scan.MANIFEST)
        self.assertEqual(saved["historic"]["rows"], 10)
        self.assertEqual(saved["scale"]["rows"], 180)
        with self.assertRaisesRegex(ValueError, "Different training"):
            hold.select(self.work, self.out)

    def test_evaluation_loader_binds_all_files_and_both_archives(self):
        from benchmarks.evaluation import v64_holdout as evaluation

        for name in hold.FILES_TO_SEAL:
            save(self.out / name, [])
        spec = dict(selection=openings.SCALE, historic=scan.MANIFEST, tables=panels.TABLES,
                    suites={name: dict(starts=96, families=96, largest=1) for name in openings.SUITE_NAMES},
                    puzzles=8192, endgames=2048,
                    files={name: hold.digest(self.out / name) for name in hold.FILES_TO_SEAL})
        save(self.out / "manifest.json", spec)
        sha = hold.digest(self.out / "manifest.json")
        data = dict(manifest=sha, contacts=0, historic_rows=10_000_000, scale_rows=180_000_000,
                    checked_puzzles=8192, repeated_endings=2048, repeated_opening_grades=576)
        receipt, pins = self.out / "verified.json", self.work / "pins.json"

        def pin(values):
            for file in (receipt, pins):
                file.unlink(missing_ok=True)
            save(receipt, values)
            save(pins, dict(manifest=sha, verified=hold.digest(receipt)))

        with patch.object(evaluation, "PINS", pins):
            for bad in (dict(contacts=1), dict(historic_rows=9_999_999), dict(scale_rows=60_000_000),
                        dict(manifest="wrong"), dict(repeated_opening_grades=574)):
                pin(dict(data, **bad))
                with self.assertRaisesRegex(ValueError, "required checks"):
                    evaluation.verified(self.work)
            pin(data)
            self.assertEqual(set(evaluation.opening_files(self.work)), set(openings.SUITE_NAMES))
            (self.out / "placements.bin").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "digest"):
                evaluation.verified(self.work)
