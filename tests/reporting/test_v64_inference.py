from collections import Counter
from itertools import count, pairwise
import os
from pathlib import Path
from unittest import TestCase, skipUnless

import chess

from benchmarks.reporting import v64_inference as study


class DecisionTiming(TestCase):
    def test_balanced_order(self):
        order = [study.order(i) for i in range(4)]
        for column in zip(*order):
            self.assertEqual(sorted(column), list(range(4)))
        pairs = Counter(p for row in order for p in pairwise(row))
        self.assertEqual(len(pairs), 12)
        self.assertEqual(set(pairs.values()), {1})

    def test_clock_and_cross_batch_checks(self):
        boards = [chess.Board()]*96
        def move(batch):
            return [chess.Move.from_uci("e2e4" if len(batch) == 1 else "d2d4")]*len(batch)

        raw = {str(b): study.measure(boards, b, [move]*4, lambda: None, clock=count(0, 500000).__next__)
               for b in study.BATCHES}
        report = study.summarize(raw, boards)
        self.assertEqual(report["1"]["book"]["median_ms"], .5)
        self.assertEqual(report["32"]["blunder"]["decisions_s"], 64000)
        self.assertEqual(report["96"]["three"]["changed_vs_single"], 96)
        self.assertEqual(report["96"]["twelve"]["ratio"], 1.)
        raw["1"]["ns"][0][0][0] = 0
        with self.assertRaises(ValueError):
            study.summarize(raw, boards)

    def test_reject_unstable_and_illegal_moves(self):
        counter = count()

        def move(batch):
            return [chess.Move.from_uci("e2e4" if next(counter) % 2 else "g1f3")]*len(batch)

        for play in (move, lambda batch: [chess.Move.null()]*len(batch)):
            with self.assertRaisesRegex(ValueError, "Illegal or inconsistent"):
                study.measure([chess.Board()]*32, 32, [play]+[lambda x: [chess.Move.from_uci("b1c3")]*len(x)]*3,
                              lambda: None)

    @skipUnless(os.environ.get("V64_INFERENCE_WORK"), "Requires all four SSD players")
    def test_replay(self):
        work = Path(os.environ["V64_INFERENCE_WORK"]).resolve()
        self.assertEqual(study.run(work), study.read(work/"v64/inference/summary.json"))
