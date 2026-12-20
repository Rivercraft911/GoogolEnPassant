from unittest import TestCase

import chess

from benchmarks.reporting.v64_reuse import Counts, position


class RepeatedInputs(TestCase):
    def test_flags_and_history(self):
        a = chess.Board()
        b = a.copy()
        for m in "g1f3 g8f6 f3g1 f6g8".split():
            b.push_uci(m)
        self.assertEqual(position(a), position(b))
        b.castling_rights = 0
        self.assertNotEqual(position(a), position(b))
        for m in "e2e4 g8f6 e4e5 d7d5".split():
            a.push_uci(m)
        b = a.copy()
        b.ep_square = None
        self.assertNotEqual(position(a), position(b))
        c = chess.Board()
        c.push_uci("e2e4")
        d = c.copy()
        d.ep_square = None
        self.assertEqual(position(c), position(d))

    def test_repeats_by_weights_and_turn(self):
        c = Counts()
        for reply in ("g8f6", "g8f6", "b8c6"):
            c.add(("black", "white"), dict(candidate_white=False, opening_plies=1,
                                            line=["g1f3", reply, "b1c3"]))
        self.assertEqual(c.report(["black"])["repeats"], 2)
        self.assertEqual(c.report(["black"])["different_moves"], 1)
        self.assertEqual(c.report(["white"])["unique"], 2)
        self.assertEqual(c.report(["white"])["different_moves"], 0)
        self.assertEqual(c.report(["black","white"])["decisions"], 6)
