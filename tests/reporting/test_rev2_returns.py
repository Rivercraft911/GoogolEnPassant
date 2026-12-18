import unittest

from benchmarks.reporting.rev2_returns import BOOK, PARENT, ending_flags, game_scores, lift, verify_match


class ReturnsTest(unittest.TestCase):
    def test_old_and_new_manifests_bind_exact_model(self):
        player = dict(inference="rev2", size="blunder", variant="echo", passes=2, params=469142,
                      seed=6161, positions=533214, batch=128, steps=4166, weights_sha256="weights")
        model = dict(player, arm="terminal")
        record = dict(candidate=dict(player, metadata_sha256="meta"), opponent=PARENT,
                      openings_sha256=BOOK, cap=320, device="cpu", mlx="0.32.5",
                      python_chess="1.11.2", block_size=32,
                      rules="Greedy first maximum, queen promotions, immediate draw claims, no search")
        for fields in ({}, {"arm": "terminal"}):
            record["candidate"].update(fields)
            verify_match(record, model, "meta", "terminal")
            for mismatch in (dict(arm="reply"), dict(seed=6162), dict(weights_sha256="other")):
                with self.assertRaises(ValueError):
                    verify_match(record, dict(model, **mismatch), "meta", "terminal")
            with self.assertRaises(ValueError):
                verify_match(record, model, "other", "terminal")
            with self.assertRaises(ValueError):
                verify_match(dict(record, opponent={}), model, "meta", "terminal")
        record["candidate"]["arm"] = "shuffled"
        with self.assertRaises(ValueError):
            verify_match(record, model, "meta", "terminal")

    def test_gain_resamples_whole_families_after_pairing(self):
        # Changes cancel within family A, and across shuffles within B.
        candidate = [[1, 0, 1], [1, 0, 0]]
        control = [[0, 1, 0], [0, 1, 1]]
        result = lift(candidate, control, ["a", "a", "b"])
        self.assertEqual(result, dict(change=0, by_seed=[1/3, -1/3], ci95=[0, 0]))
        self.assertEqual(lift(candidate, control, ["a", "b", "c"])["ci95"], [-1, 1])
        with self.assertRaises(ValueError):
            lift(candidate, control[:1], ["a", "a", "b"])

    def test_score_by_color(self):
        games = [dict(candidate_white=i % 2 == 0, result=r)
                 for i, r in enumerate(["1-0", "0-1", "0-1", "1/2-1/2"])]
        self.assertEqual(game_scores(games).tolist(), [1., .25])
        games[0]["result"] = "*"
        with self.assertRaises(ValueError):
            game_scores(games)

    def test_black_endgame_results_and_order(self):
        starts = ["8/8/8/8/8/1k6/2p5/K7 b - - 0 1", "8/8/8/8/8/4k3/4P3/K7 b - - 0 1"]
        rows = [dict(fen=starts[0], line=["c2c1q"], wdl=2, result="0-1", reason="CHECKMATE"),
                dict(fen=starts[1], line=["e3e2"], wdl=0, result="1/2-1/2", reason="INSUFFICIENT_MATERIAL")]
        self.assertEqual(ending_flags(rows, starts), dict(wins=[True], draws=[True]))
        with self.assertRaises(ValueError):
            ending_flags(rows, starts[::-1])
        rows[0]["result"] = "1-0"
        with self.assertRaises(ValueError):
            ending_flags(rows, starts)
