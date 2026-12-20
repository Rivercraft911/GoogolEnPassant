import os
from pathlib import Path
from unittest import TestCase, skipUnless

import chess
import numpy as np

from benchmarks.reporting import v64_switch as study


class SwitchTests(TestCase):
    def test_decision_boundary(self):
        ticks = []
        policy = study.switched(lambda _: "A", lambda _: "B", lambda: ticks.append(1))
        board = chess.Board()
        for _ in range(59):
            board.push(chess.Move.null())
        old = board.copy()
        self.assertEqual(policy([old]), "A")
        board.push(chess.Move.null())
        self.assertEqual(policy([board, board]), "B")
        board.push(chess.Move.null())
        self.assertEqual(policy([board]), "B")
        self.assertEqual(len(ticks), 3)
        with self.assertRaises(ValueError):
            policy([board, old])

    def test_fixed_prefix_and_scores(self):
        def game(white, result, n=62, last="a"):
            return dict(candidate_white=white, opening=0, opening_plies=14, result=result,
                        line=["a"]*(n-1)+[last])
        first = [game(True, "1-0", 60), game(False, "1-0"), game(True, "1/2-1/2"), game(False, "*")]
        second = [first[0], game(False, "0-1", last="x"), game(True, "0-1", last="y"), first[3]]
        self.assertEqual(study.continuations(first, second), dict(
            games=4, reached=3, changed=2, better=1, worse=1, unchanged=1, incomplete=1))
        for i, change in [(0, game(True, "1-0")), (1, game(True, "0-1")), (1, game(False, "0-1", 61))]:
            with self.assertRaises(ValueError):
                study.continuations([first[i]], [change])
        second[1]["line"][60] = "x"
        with self.assertRaises(ValueError):
            study.continuations(first, second)

    def test_phase_contributions(self):
        array = np.repeat(np.array([[0, .5], [.5, 0], [1, 1], [1, .5]])[..., None], 2, axis=2)
        z = {k: study.contrast(array, c) for k, c in study.CONTRASTS.items()}
        np.testing.assert_array_equal(z["earlier"] + z["later"], z["total"])
        np.testing.assert_array_equal(z["earlier"] - z["later"], z["earlier_minus_later"])
        np.testing.assert_array_equal(z["earlier"][:, 0], [.75, .5])
        np.testing.assert_array_equal(z["later"][:, 0], [.25, -.5])
        with self.assertRaises(ValueError):
            study.contrast(array[:3], study.CONTRASTS["later"])

    def test_uncertain_score_uses_both_bounds(self):
        values = np.array([[[0, 1]], [[.5, .5]], [[0, 1]], [[1, 1]]])
        coeff = study.CONTRASTS
        np.testing.assert_equal(study.contrast(values, coeff["total"]), [[0, 1]])
        np.testing.assert_equal(study.contrast(values, coeff["later"]), [[-.25, .75]])
        np.testing.assert_equal(study.contrast(values, coeff["earlier_minus_later"]), [[-.5, .5]])

    @skipUnless(os.getenv("V64_SWITCH_WORK"), "Set V64_SWITCH_WORK to replay the handoff games")
    def test_all_receipts(self):
        work = Path(os.environ["V64_SWITCH_WORK"]).resolve()
        through = int(os.environ.get("V64_SWITCH_THROUGH", "30"))
        saved = study.games.read(work/f"v64/switch/6411/book-6411-switch-{through}m.json")
        self.assertEqual(saved, study.run(work, through))
        src = study.games.read(work/f"v64/extra-eval/book-6411-extra-{through}m.json")
        for name, rival in saved["results"].items():
            self.assertEqual(sum(r["games"] for r in rival["scores"].values()), 2560)
            older = saved["marks"]["A"]
            old = src["games"]["changes"][f"{through}m-{older}m"][name]
            self.assertEqual(rival["effects"]["total"]["bounds"], old["bounds"])
            self.assertEqual(rival["effects"]["total"]["interval"], old["paired_bootstrap_95pct"])
