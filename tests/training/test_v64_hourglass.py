from unittest import TestCase

from benchmarks.training import v64_hourglass as study


class SpeedGate(TestCase):
    def test_baseline_and_depth(self):
        runs = [{k: dict(rate=s*z) for k, s in zip(study.PARAMS, (100, 120, 150, 132), strict=True)}
                for z in (1., 2., .5)]
        self.assertEqual(study.gate(runs)["selected"], "inner2")
        runs[0]["inner2"]["rate"] = 131
        self.assertEqual(study.gate(runs)["selected"], "inner1")
        runs[2]["inner1"]["rate"] = 65
        self.assertIsNone(study.gate(runs)["selected"])
        with self.assertRaises(ValueError):
            study.gate(runs[:-1])
        runs[1]["128x4"]["rate"] = float("nan")
        with self.assertRaises(ValueError):
            study.gate(runs)
        del runs[1]["128x4"]
        with self.assertRaises(ValueError):
            study.gate(runs)
