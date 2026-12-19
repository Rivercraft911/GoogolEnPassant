from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import numpy as np

from benchmarks.data import rev2_scale_openings as pool
from benchmarks.data.rev2_scale_pool import holdout_books
from gep.board import uci_to_idx


def start(name, line, a=10, b=-12):
    return dict(suite=name, eco="B12" if name == "realistic" else None, line=line.split(),
                scores=[dict(cp=a), dict(cp=b)])


LINES = [
    start("realistic", "e2e4 c7c6 d2d4 d7d5 b1c3"),
    start("balanced", "c2c4 e7e5 g2g3 g8f6"),
    start("chaotic", "a2a3 a7a5 h2h3 h7h5"),
]


class ScaleOpenings(unittest.TestCase):
    def test_additional_protected_roots_are_pinned(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = work / "v63/scale-openings"
        folder.mkdir(parents=True)
        names = {}
        for row in LINES:
            path = folder / (row["suite"] + ".json")
            pool.save(path, [row["line"]])
            names[row["suite"]] = dict(starts=1, sha256=pool.digest(path))
        plan = folder / "manifest.json"
        pool.save(plan, dict(suites=names))
        sha = pool.digest(plan)
        self.assertEqual(holdout_books(work, sha), {
            f"v63/scale-openings/{k}.json": item["sha256"] for k, item in names.items()})
        (folder/"balanced.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "digest"):
            holdout_books(work, sha)

    def test_both_engine_budgets_must_pass(self):
        for c in (-26, 26, None):
            self.assertFalse(pool.qualifies(start("balanced", "", a=c)))
            self.assertFalse(pool.qualifies(start("balanced", "", b=c)))
        self.assertTrue(pool.qualifies(start("balanced", "", -25, 25)))
        self.assertFalse(pool.qualifies(dict(LINES[0], scores=[dict(cp=12)])))

    def test_deterministic_and_distinct_families(self):
        self.assertEqual(pool.choose(LINES, 1), {r["suite"]: [r] for r in LINES})
        common = start("balanced", "e2e4 c7c6 d2d4 d7d5 e4d5")
        with self.assertRaisesRegex(ValueError, "eligible balanced"):
            pool.choose([LINES[0], common, LINES[2]], 1)

    def test_replay_tracks_side_and_later_branches(self):
        x, moves, counts = pool.encoded(LINES)
        self.assertEqual(x.dtype, np.uint8)
        for i, row in enumerate(LINES):
            held = set()
            board = pool.position_after(row["line"], held)
            self.assertFalse(held)
            expected = {divmod(uci_to_idx(m.uci(), board.turn == chess.BLACK), 64) for m in board.legal_moves}
            self.assertEqual(expected, set(map(tuple, moves[i, :counts[i]])))
        pool.position_after(LINES[0]["line"] + ["g8f6", "g1f3"], held)
        self.assertEqual(len(held), 2)
        with self.assertRaisesRegex(ValueError, "Null"):
            pool.position_after(["0000"])

    def test_reverse_lookup_uses_only_contacts(self):
        class Empty:
            def nkeys(self):
                return 0

        probes, archive = Empty(), Empty()
        roots = pool.encoded(LINES)
        mask = np.asarray([False, True, True])
        observed = []

        def lookup(table, x, m, c, *, mask=None, protect=False):
            observed.append((table, len(x), protect))
            if not protect:
                return np.asarray([1, 0, 3] if table is probes else [0, 2, 3])

        with patch.object(pool, "scan", side_effect=lookup):
            count, contacts, hits = pool.intersections(probes, archive, roots, [(roots, mask)])
        self.assertEqual((count, contacts, hits.tolist()), (2, 1, [0, 2, 3]))
        self.assertEqual(observed, [(probes, 3, True), (probes, 3, False),
                                    (archive, 1, True), (archive, 3, False)])

    def test_separate_families_in_realistic_suite(self):
        more = [
            start("realistic", "e2e4 c7c6 d2d4 d7d5 e4e5"),
            start("realistic", "d2d4 d7d5 c2c4 e7e6"),
            start("balanced", "g1f3 d7d6 b2b3 e7e5"),
            start("chaotic", "b1a3 b7b5 h2h3 d7d5"),
        ]
        selected = pool.choose(LINES + more, 2)
        self.assertEqual(len({pool.keys(r["line"])[0] for r in selected["realistic"]}), 2)
        self.assertEqual(selected, pool.choose(LINES + more, 2))
