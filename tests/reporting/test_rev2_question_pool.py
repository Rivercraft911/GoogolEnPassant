from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmarks.reporting import rev2_question_pool as cases


class PoolTest(TestCase):
    @patch.object(cases, "COUNT", 2)
    def test_common_families_and_unresolved_games_survive_pooling(self):
        groups = {name: ["shared", name] for name in cases.BOOKS}
        values = {}
        for name in cases.BOOKS:
            data = {"parent_l1": np.full((1, 2, 2), .5)}
            for a in ("imitate", "outcome", "reverse"):
                for k in ("parent", "l1"):
                    data[f"{a}_{k}"] = np.full((2, 2, 2), .5)
            data["outcome_l1"][:, 0] = [0, 1]
            values[name] = data
        report = cases.pool(values, groups)
        self.assertEqual(report["families"], 4)
        self.assertEqual(report["scores"]["outcome_l1"]["grouped"]["largest"], 3)
        self.assertEqual(report["contrasts"]["outcome_l1_minus_parent_l1"]["bounds"], [-.25, .25])
        self.assertEqual(report["scores"]["parent_l1"]["games"], 12)
        self.assertEqual(report["scores"]["outcome_l1"]["games"], 24)
        values[cases.BOOKS[0]]["outcome_l1"][0, 0, :] = [1., 0.]
        with self.assertRaisesRegex(ValueError, "complete"):
            cases.pool(values, groups)
