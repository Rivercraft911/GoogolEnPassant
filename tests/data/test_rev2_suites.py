import unittest

import chess

from benchmarks.data.rev2_suites import eligible, key_at, named, select


SPANISH = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7"
QUEENS = "1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 5. e3 O-O"


def line(pgn):
    b = chess.Board()
    for token in pgn.split():
        if not token.endswith("."):
            b.push_san(token)
    return [m.uci() for m in b.move_stack]


def row(pgn, a, b, eco="C84"):
    return dict(eco=eco, line=line(pgn), scores=[dict(cp=a), dict(cp=b)])


class SuitesTest(unittest.TestCase):
    def test_preserves_named_history_and_collects_short_prefixes(self):
        prefixes = set()
        data = [dict(eco="B20", name="short", pgn="1. e4 c5 2. Nf3 d6"),
                dict(eco="C84", name="long", pgn=SPANISH + " 6. Re1")]
        records = list(named(data, prefixes))
        self.assertEqual(len(records), 1)
        self.assertEqual(len(prefixes), 2)
        self.assertEqual(records[0][1]["line"], line(SPANISH + " 6. Re1"))
        self.assertIn(key_at(line(SPANISH), 4), prefixes)

    def test_requires_two_numeric_evaluations_within_limit(self):
        self.assertTrue(eligible(row(SPANISH, 25, -25), "balanced"))
        for first, last in [(26, 0), (0, -26), (None, 0), (0, None)]:
            self.assertFalse(eligible(row(SPANISH, first, last), "balanced"))
        self.assertFalse(eligible(dict(eco="B20", scores=[dict(cp=0)]), "realistic"))
        self.assertTrue(eligible(row(SPANISH, -125, 40), "realistic"))
        self.assertFalse(eligible(row(SPANISH, 0, 0), "chaotic"))
        odd = row("1. g4 h6 2. h3 b6 3. e3 a5 4. Ba6 Bxa6", 12, -150, None)
        self.assertTrue(eligible(odd, "chaotic"))
        self.assertFalse(eligible(odd, "realistic"))

    def test_cannot_reuse_a_named_branch(self):
        odd = row("1. b4 h6 2. c4 e5 3. h4 Ne7 4. Nh3 b6", 22, -40, None)
        rows = [row(SPANISH, 10, -8), row(SPANISH + " 6. Re1", 80, 20), odd]
        with self.assertRaisesRegex(ValueError, "realistic"):
            select(rows, count=1)
        rows.append(row(QUEENS, 28, 28, "D60"))
        books = select(rows, count=1)
        self.assertEqual(books["balanced"], [rows[0]])
        self.assertEqual(books["realistic"], [rows[-1]])
        self.assertEqual(books["chaotic"], [odd])
        self.assertEqual(select(rows, count=1), books)
