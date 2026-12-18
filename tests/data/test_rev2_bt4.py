import unittest

import chess
import numpy as np

from benchmarks.data.rev2_bt4 import archive_planes, history_planes, indices, legal_policy, POLICY
from benchmarks.evaluation.rev2_teacher import evaluate, summarize
from benchmarks.evaluation.rev2_teacher_audit import NODES, rescore
from benchmarks.selfplay.rev2_pairs import inputs
from gep.board import encode_boards


def board(line):
    result = chess.Board()
    for move in line.split():
        result.push_uci(move)
    return result


class TeacherTests(unittest.TestCase):
    def test_sensitivity_judge_child_frame_and_exact_agreement(self):
        from unittest.mock import Mock
        engine = Mock()
        wdl = chess.engine.PovWdl(chess.engine.Wdl(600, 300, 100), chess.BLACK)
        engine.analyse.return_value = dict(wdl=wdl, nodes=NODES, depth=14)
        row = dict(moves=dict(l1="e2e4", archive_input="d2d4", history="d2d4"))
        result = rescore(engine, [], row)
        self.assertEqual(result["grade"]["e2e4"]["points"], .25)
        self.assertEqual(engine.analyse.call_count, 2)
        self.assertEqual(engine.analyse.call_args.args[1].nodes, NODES)
        row["moves"]["l1"] = "d2d4"
        self.assertIs(rescore(None, [], row), row)

    def test_slots_include_castle_ep_and_queen_promotion(self):
        boards = [chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
                  board("e2e4 a7a6 e4e5 d7d5"), chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")]
        data, rows = inputs(boards)
        keys = indices(data["x"], data["m"], data["legal"])
        support = [{m.uci(): int(k) for k, (_, m) in zip(row, legal)}
                   for row, legal in zip(keys, rows)]
        self.assertEqual((support[0]["e1g1"], support[0]["e1c1"]), (103, 97))
        self.assertEqual(POLICY[0, 4, 6], 102)
        self.assertEqual((support[1]["e5d6"], support[2]["a7a8q"]), (1041, 1792))
        self.assertEqual(POLICY[1, 55, 63], 1855)
        logits = np.full((3, 1858), -1000., np.float32)
        logits[np.arange(3), [103, 1041, 1792]] = 1000.
        p = legal_policy(logits, keys, data["legal"])
        np.testing.assert_array_equal(p.sum(1), [1.] * 3)
        self.assertFalse(p[~data["legal"]].any())
        self.assertEqual([r[k][1].uci() for r, k in zip(rows, p.argmax(1))],
                         ["e1g1", "e5d6", "a7a8q"])
        data["m"][0, 1] = data["m"][0, 0]
        with self.assertRaises(ValueError):
            indices(data["x"], data["m"], data["legal"])

    def test_fen_history_and_true_history_have_different_evidence(self):
        boards = [chess.Board(), board("e2e4"), board("e2e4 a7a6 e4e5 d7d5"),
                  board("g1f3 g8f6 f3g1 f6g8")]
        x, aux, _ = encode_boards(boards)
        archive = archive_planes(x, aux).reshape(4, 112, 64)
        history = history_planes(boards).reshape(4, 112, 64)
        self.assertFalse(archive[0, 13:104].any())
        self.assertTrue(archive[:, 104:108].all())
        self.assertTrue(archive[:, 111].all())
        self.assertFalse(archive[:, 108:111].any())
        self.assertTrue(history[1, 108].all())
        self.assertTrue(history[3, 12].all())
        self.assertEqual(history[3, 109, 0], 4)
        self.assertEqual((archive[2, 6, 35], archive[2, 19, 35], archive[2, 19, 51]), (1, 0, 1))
        np.testing.assert_array_equal(history[2, :26], archive[2, :26])
        self.assertFalse(history[1, 26:104].any())
        x[2, 35] = 0
        with self.assertRaises(ValueError):
            archive_planes(x, aux)

    def test_both_castling_bits_and_black_mover(self):
        b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b Kq - 12 10")
        data, rows = inputs([b])
        support = indices(data["x"], data["m"], data["legal"])[0]
        self.assertEqual(support[[m.uci() for _, m in rows[0]].index("e8c8")], 97)
        p = archive_planes(data["x"], data["aux"])
        np.testing.assert_array_equal(p[0, 104:108, 0, 0], [1, 0, 0, 1])
        with self.assertRaisesRegex(ValueError, "standard game"):
            history_planes([b])

    def test_score_agreements_as_ties_and_never_promote_from_history_alone(self):
        result = evaluate(None, board("f2f3 e7e5 g2g4"), "d8h4")
        self.assertEqual(result["points"], 1.)
        rows = [dict(game=i, late=bool(i % 2), moves=dict(l1="a", archive_input="a", history="b"),
                     grade={"a": dict(points=.2), "b": dict(points=.7)}) for i in range(8)]
        report = summarize(rows)
        self.assertEqual(report["archive_input"]["ci95"], [0., 0.])
        self.assertIsNone(report["archive_input"]["disagreements_only"])
        self.assertFalse(report["advance"])
        for item in rows:
            item["moves"]["archive_input"] = "b"
        self.assertTrue(summarize(rows)["advance"])
        rows[0]["game"] = rows[1]["game"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            summarize(rows)
