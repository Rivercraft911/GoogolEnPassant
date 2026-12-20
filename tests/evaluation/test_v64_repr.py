import unittest
from contextlib import nullcontext
from unittest.mock import Mock

import chess
import chess.engine
import numpy as np

from benchmarks.evaluation import v64_repr as direct
from benchmarks.evaluation import v64_repr_soft as soft
from benchmarks.reporting import v64_repr as report


class MarginalTest(unittest.TestCase):
    def test_four_legal_edges_hide_pairing(self):
        board = chess.Board("4k3/8/8/8/8/8/4K3/R2R4 w - - 0 1")
        moves = [board.parse_uci(m) for m in ("a1b1", "a1c1", "d1b1", "d1c1")]
        self.assertTrue(direct.crossed(board, moves[0], moves[3]))
        self.assertFalse(direct.crossed(board, moves[0], moves[1]))
        for p in ([.4, .1, .05, .45], [.1, .4, .35, .15]):
            q, product = direct.reconstruct(moves, np.array(p))
            np.testing.assert_allclose(q, [.225, .275, .225, .275], atol=1e-10)
            np.testing.assert_allclose(q, product, atol=1e-10)

    def test_legal_mask_can_force_exact_recovery(self):
        moves = [chess.Move.from_uci(m) for m in ("a1b1", "a1c1", "d1c1", "h1h2")]
        p = np.array([.39999999, 1e-8, .4, .2])
        q, product = direct.reconstruct(moves, p)
        np.testing.assert_allclose(q, p, atol=1e-10)
        self.assertGreater(np.abs(product - p).sum(), .1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            direct.reconstruct([moves[0]]*4, p)
        with self.assertRaises(ValueError):
            direct.reconstruct(moves, p * 2.)
        board = chess.Board()
        self.assertFalse(direct.crossed(board, board.parse_uci("a2a4"), board.parse_uci("b2b4")))

    def test_recover_sparse_additive_input_and_marginals(self):
        rng = np.random.default_rng(64081)
        for _ in range(20):
            mask = rng.random((9, 9)) < .25
            np.fill_diagonal(mask, True)
            z = rng.normal(size=(9, 1)) + rng.normal(size=(1, 9))
            p = np.where(mask, np.exp(z), 0.)
            p /= p.sum()
            got = direct.max_entropy(mask, p.sum(1), p.sum(0))
            np.testing.assert_allclose(got, p, atol=1e-10)
            self.assertEqual(np.count_nonzero(got[~mask]), 0)

    def test_last_unbounded_grade_and_point_of_view(self):
        b = chess.Board()
        engine = Mock()

        def info(wins, **extra):
            wdl = chess.engine.PovWdl(chess.engine.Wdl(wins, 100, 900-wins), chess.BLACK)
            return dict(wdl=wdl, pv=[b.parse_uci("e2e4")], **extra)

        engine.analysis.return_value = nullcontext([info(100), info(500), info(800, lowerbound=True)])
        self.assertEqual(direct.grade(engine, b, chess.WHITE, 1000), 900)
        engine.analysis.return_value = nullcontext([info(500, upperbound=True)])
        with self.assertRaisesRegex(ValueError, "complete"):
            direct.grade(engine, b, chess.WHITE, 1000)


class SoftTest(unittest.TestCase):
    def test_no_queries_when_total_variation_is_too_small(self):
        q = [np.array([.52, .48]), np.array([.5, .5])]
        p = [np.array([.5, .5])] * 2
        result = soft.certify(q, p, lambda *_: self.fail("Unneeded grade"))
        self.assertEqual((result["calls"], result["sign"]), (0, 0))
        self.assertEqual(list(soft.chunks(range(4), 2)), [(0, 1), (2, 3)])
        with self.assertRaises(ValueError):
            list(soft.chunks(range(3), 2))

    def test_bounds_match_exhaustive_enumeration(self):
        rng = np.random.default_rng(64402)
        seen = set()
        for _ in range(200):
            a, b = (int(n) for n in rng.integers(1, 30, 2))
            scores = [rng.random(a), rng.random(b)]
            q, p = ([rng.dirichlet(np.ones(k)) for k in (a, b)] for _ in range(2))
            result = soft.certify(q, p, lambda side, j: scores[side][j])
            x, y = (w[0] @ scores[0] - w[1] @ scores[1] for w in (q, p))
            expected = int(x >= soft.MARGIN and y <= -soft.MARGIN)
            expected -= int(x <= -soft.MARGIN and y >= soft.MARGIN)
            self.assertEqual(result["sign"], expected)
            self.assertTrue(np.all(np.asarray(result["lower"]) <= np.array([x, y, x-y]) + 1e-12))
            self.assertTrue(np.all(np.asarray(result["upper"]) >= np.array([x, y, x-y]) - 1e-12))
            seen.add(expected)
        self.assertEqual(seen, {-1, 0, 1})

    def test_score_direction_switches_between_reply_and_root(self):
        pair = [dict(joint="a", projected="b"), dict(joint="x", projected="x")]
        scores = [dict(joint=800, projected=1200, unrestricted=800),
                  dict(joint=1000, projected=1000, unrestricted=1000)]
        results = {str(b):scores for b in direct.BUDGETS}
        c = report.top_counts(pair, results)
        self.assertEqual(c["joint_reply_better_05_both"], 1)
        self.assertEqual(c["joint_root_better_05_deep"], 1)
        self.assertEqual(c["repeated_reversals"], 1)
        scores[1]["projected"] += 1
        with self.assertRaisesRegex(ValueError, "one reply"):
            report.top_counts(pair, results)

    def test_reject_uncertified_reversal(self):
        t = dict(sign=0, calls=4, lower=[-.1, -.1, -.2], upper=[.1, .1, .2])
        with self.assertRaisesRegex(ValueError, "Uncertified"):
            report.soft_counts(dict(tests=[t]), .2)
