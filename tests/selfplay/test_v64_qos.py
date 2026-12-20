from unittest import TestCase

from benchmarks.selfplay import v64_qos as qos


class PriorityTests(TestCase):
    def test_require_all_speeds_and_matching_choices(self):
        trials = [{mode: {k: dict(mlx="probe", moves=str(i), rate=rate) for k in qos.PLAYERS}
                   for mode, rate in (("background", 10.), ("nice", 12.+i))}
                  for i in range(3)]
        result = qos.summary(trials)
        self.assertTrue(result["qualified"])
        self.assertEqual(result["players"]["book"]["median_gain"], 1.3)
        trials[2]["nice"]["l1"]["rate"] = 9.
        self.assertFalse(qos.summary(trials)["qualified"])
        trials[2]["nice"]["l1"]["rate"] = 14.
        trials[0]["nice"]["book"]["moves"] = "other"
        self.assertFalse(qos.summary(trials)["qualified"])
        with self.assertRaises(ValueError):
            qos.summary(trials[:2])
        trials[0]["nice"]["book"]["mlx"] = "other"
        with self.assertRaises(ValueError):
            qos.summary(trials)
