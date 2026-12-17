import unittest

from benchmarks.evaluation.echo3 import check_play, check_student, paired


def pair(i, white_result, black_result):
    return [dict(opening=i, candidate_white=white, line=["e2e4", "e7e5"], opening_plies=1,
                 result=result, reason="PLY_LIMIT" if result == "*" else "CHECKMATE")
            for white, result in ((True, white_result), (False, black_result))]


class Echo3MatchesTests(unittest.TestCase):
    def test_change_resamples_the_same_openings_and_both_colors(self):
        parent, student = [], []
        for i in range(64):
            # Alternate losses and splits. Each opening improves by half a point.
            parent.extend(pair(i, "0-1" if i % 2 else "1-0", "1-0"))
            student.extend(pair(i, "1-0", "1-0" if i % 2 else "0-1"))
        result = paired(parent, student[::-1])
        self.assertEqual(result["delta_score"], .5)
        self.assertEqual(result["delta_paired_bootstrap_95pct"], [.5, .5])
        self.assertEqual(paired(student, parent)["delta_score"], -.5)
        parent[0].update(result="*", reason="PLY_LIMIT")
        self.assertIsNone(paired(parent, student)["delta_score"])
        self.assertIsNone(paired(student, parent)["delta_paired_bootstrap_95pct"])

    def test_unmatched_openings(self):
        parent = pair(0, "1-0", "0-1")
        other = pair(0, "1-0", "0-1")
        for game in other:
            game["line"][0] = "d2d4"
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            paired(parent, other)

    def test_family_and_source_checks(self):
        source = dict(weights_sha256="base")
        hashes = dict(games_sha256="games", openings_sha256="openings")
        manifest = dict(parent=source, sampled_games=2, reserved_openings=1, **hashes)
        games = pair(0, "1-0", "1-0")
        for game in games:
            game.update(line="e2e4 e7e5 g1f3 b8c6".split(), opening_plies=3)
        check_play(manifest, source, hashes, games, [["c2c4"]])
        for change in (dict(parent={}), dict(games_sha256="bad"), dict(openings_sha256="bad")):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                check_play({**manifest, **change}, source, hashes, games, [["c2c4"]])
        for line in ("e2e4 e7e5 g1f3", "g1f3 e7e5 e2e4"):
            with self.assertRaisesRegex(ValueError, "families"):
                check_play(manifest, source, hashes, games, [line.split()])

    def test_student_identity(self):
        source, hashes = dict(weights_sha256="base"), dict(games_sha256="games")
        info = dict(arm="reset", parent_sha256="base", games_sha256="games")
        check_student(info, "reset", source, hashes)
        for key in info:
            with self.assertRaises(ValueError):
                check_student({**info, key: "other"}, "reset", source, hashes)
