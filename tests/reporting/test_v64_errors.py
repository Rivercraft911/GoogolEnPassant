import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from benchmarks.reporting import v64_errors as errors


class ErrorsTest(TestCase):
    def test_same_number_solved_different_groups(self):
        old = np.array([1, 0, 0, 1, 1], dtype=bool)
        new = np.array([0, 1, 1, 0, 1], dtype=bool)
        teacher = np.array([1, 0, 0, 0, 0], dtype=bool)
        pawn = np.array([1, 1, 0, 1, 0], dtype=bool)
        rows = errors.compare(old, new, teacher, pawn)
        self.assertEqual(rows["all"]["change"], 0)
        self.assertEqual(rows["solved"]["lost"], 1)
        self.assertEqual(rows["missed"]["change"], .25)
        self.assertEqual(rows["both_missed"]["retained"], 1)
        self.assertEqual(rows["both_missed"]["gained"], 1)
        self.assertEqual(rows["both_missed"]["n"], 2)
        self.assertEqual(errors.compare(old, new, teacher, pawn), rows)
        for wrong in (teacher[:-1], teacher.astype(int), np.ones_like(teacher)):
            with self.assertRaises(ValueError):
                errors.compare(old, new, wrong, pawn)

    def test_protocol_names_only(self):
        ref = {"evaluator": "1", "sources": {"cases": "a"}}
        errors.check_protocol({"checks": "1", "sources": ref["sources"]}, ref)
        for bad in (dict(ref, checks="1"), dict(ref, evaluator="2"), dict(ref, sources={})):
            with self.assertRaises(ValueError):
                errors.check_protocol(bad, ref)

    def test_both_checksum_formats_and_mutated_case(self):
        spec = {"version": 1}
        identity = dict(weights="w", protocol=errors.stamp(spec))
        row = dict(identity=identity, cases={"puzzles": [0]*10_000})
        sha = errors.stamp(row)
        for geometry in (False, True):
            with TemporaryDirectory() as name:
                folder = Path(name)
                path = (folder/"puzzles" if geometry else folder)/errors.stamp(identity)
                path.mkdir(parents=True)
                path = path/("cases.json" if geometry else "puzzles.json")
                errors.save(path, dict(record=row, sha256=sha))
                key = errors.digest(path) if geometry else sha
                fit = dict(weights="w", checks=dict(puzzles=key))
                cache = errors.receipts(folder, geometry=geometry)
                self.assertEqual(errors.flags(cache, spec, fit).sum(), 0)
                for bad in (dict(fit, checks={"puzzles": "missing"}), dict(fit, weights="other"),
                            dict(fit, stats=dict(puzzles=dict(count=1)))):
                    with self.assertRaises(ValueError):
                        errors.flags(cache, spec, bad)
                with self.assertRaises(ValueError):
                    errors.flags(cache, {}, fit)
                changed = errors.read(path)
                changed["record"]["cases"]["puzzles"][0] = 1
                path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    errors.receipts(folder, geometry=geometry)

    @skipUnless(os.getenv("V64_ERRORS_WORK"), "Requires all alternative puzzle receipts")
    def test_replay(self):
        work = Path(os.environ["V64_ERRORS_WORK"])
        result = errors.run(work)
        self.assertEqual(result, errors.read(work/"v64/scale-eval/book-6411-errors.json"))
        self.assertEqual(len(result["changes"]), 12)
        for row in result["changes"].values():
            self.assertEqual(row["missed"]["n"], 1915)
            self.assertEqual(row["both_missed"]["n"], 1561)
            for role, key in (("reference", "lost"), ("challenger", "gained")):
                self.assertEqual(row["all"]["retained"]+row["all"][key],
                                 result["players"][row[role]]["solved"])
