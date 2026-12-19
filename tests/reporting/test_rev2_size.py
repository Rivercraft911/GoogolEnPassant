import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.reporting import rev2_size as study


class SizeTest(unittest.TestCase):
    def test_changes_hold_the_family_and_seed_fixed(self):
        old = np.repeat(np.array([[.25, .5, .75], [.5, .5, .25], [0., .25, .75]])[:, :, None], 2, axis=2)
        result = study.changes({1: old, 5: old + .125, 10: old + .25}, ["a", "a", "b"])
        for key, diff in (("10m-1m", .25), ("5m-1m", .125), ("10m-5m", .125)):
            self.assertEqual(result[key]["grouped"]["families"], 2)
            self.assertEqual(result[key]["grouped"]["paired_bootstrap_95pct"], [diff, diff])
            self.assertEqual(result[key]["by_seed"], [[diff, diff]] * 3)

    def test_difference_of_differences_carries_both_incomplete_results(self):
        before = np.tile([.25, .5], (3, 4, 1))
        after = np.tile([.5, .75], (3, 4, 1))
        earlier = study.spread(before, after)
        later = study.spread(after, before)
        np.testing.assert_equal(study.spread(later, earlier), np.tile([0., 1.], (3, 4, 1)))
        with self.assertRaises(ValueError):
            study.spread(before, after[:2])
        with self.assertRaises(ValueError):
            study.spread(before[..., ::-1], after)
        with self.assertRaises(ValueError):
            study.measure(before, ["a"])

    def test_combine_seeds_and_detect_tampered_games(self):
        roots, runs = [], []
        with tempfile.TemporaryDirectory() as tmp:
            for i, result in enumerate(("1-0", "*", "1/2-1/2")):
                folder = Path(tmp)/str(i)
                roots.append(folder)
                folder.mkdir()
                games = [dict(result=tag, candidate_white=side, reason="test")
                         for side, tag in ((True, result), (False, "0-1"))]
                block = folder/"block-000000.json"
                study.save(block, dict(games=games))
                row = dict(openings_sha256="fixed", blocks_sha256={block.name: study.digest(block)},
                           **study.matches.summarize([games]))
                study.save(folder/"summary.json", row)
                runs.append(row)
            report, values = study.combine(roots, runs, "fixed", ["a"])
            self.assertEqual(report["games"], 6)
            self.assertEqual(report["incomplete"], 1)
            self.assertEqual(report["wins"], 4)
            self.assertEqual(values.shape, (3, 1, 2))
            np.testing.assert_allclose(report["bounds"], [4.5/6, 5.5/6])
            with self.assertRaisesRegex(ValueError, "openings"):
                study.combine(roots, runs, "different", ["a"])
            block.write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                study.combine(roots, runs, "fixed", ["a"])


if __name__ == "__main__":
    unittest.main()
