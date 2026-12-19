import unittest

import mlx.core as mx

from benchmarks.models.rev2 import build
from benchmarks.training.rev2_third import ARM, SIZES, budget, short


class ThirdTrainingTest(unittest.TestCase):
    def test_only_passes_change_in_the_model_and_recipe(self):
        with mx.stream(mx.cpu):
            for name in SIZES:
                plan = short.schedule(name)
                a = budget.initial(lambda: build(name, "echo"), plan["seed"])
                b = budget.initial(lambda: build(name, "repeat"), plan["seed"])
                self.assertEqual(a, b)
                self.assertEqual(a["params"], short.SIZES[name])
                self.assertEqual(build(name, "echo").passes, 2)
                self.assertEqual(build(name, ARM["variant"]).passes, 3)
                self.assertEqual(dict(ARM, variant="echo"), short.RECIPE)
