import chess
from unittest import TestCase

from benchmarks.selfplay import v64_memo as study


class DecisionTests(TestCase):
    def test_keys_and_independent_models(self):
        calls = []
        def pick(boards):
            calls.append(len(boards))
            return [next(iter(b.legal_moves)) for b in boards]
        first = study.Decisions(pick)
        b = chess.Board()
        c = b.copy()
        c.castling_rights = 0
        a, repeat, other = first([b, b.copy(), c])
        self.assertEqual(a, repeat)
        self.assertEqual(first([c, b]), [other, a])
        self.assertEqual((first.total, first.reused), (5, 3))
        self.assertEqual(calls, [2])
        second = study.Decisions(lambda boards: [chess.Move.from_uci("e2e4") for _ in boards])
        self.assertNotEqual(a, second([b])[0])
        with self.assertRaises(ValueError):
            first.record(study.position(b), second([b])[0])
        with self.assertRaises(ValueError):
            first([chess.Board(chess960=True)])

    def test_cost_and_speed(self):
        records = [dict(plies=4, players=[dict(total=2, reused=1), dict(total=2, reused=0)],
                        plain=2., lookup=1.) for _ in range(6)]
        cost = study.summarize(records, 7.)
        self.assertEqual(cost["trials_to_recover_setup"], 2)
        self.assertEqual(cost["fraction_reused"], .25)
        self.assertTrue(cost["qualifies"])
        for row in records[:2]:
            row["lookup"] = 5.
        cost = study.summarize(records, 7.)
        self.assertIsNone(cost["trials_to_recover_setup"])
        self.assertFalse(cost["qualifies"])
        records[-1]["plies"] = 5
        with self.assertRaises(ValueError):
            study.summarize(records, 7.)
