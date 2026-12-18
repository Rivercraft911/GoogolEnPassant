from pathlib import Path
import unittest
from unittest.mock import patch

from benchmarks.reporting import rev2_growth as growth


class GrowthTests(unittest.TestCase):
    def test_parent_binding(self):
        seeds = [6371, 6372]
        final = {k: {s: Path(k) / str(s) / "model.safetensors" for s in seeds} for k in growth.ARMS}
        early = {k: {s: p.parent / "at-5000000" / p.name for s, p in row.items()} for k, row in final.items()}

        def receipt(p):
            if p.name.isdecimal():
                return dict(seed=int(p.name), metadata=str(p), weights="later")
            return dict(parent=str(p.parent), seed=int(p.parent.name), schedule_positions=10_000_000,
                        weights="early")

        row = dict(size="book", positions=5_000_000)
        with patch.object(growth, "read", return_value=row), patch.object(growth, "checkpoint", receipt):
            growth.link(final, early, seeds, "book")
            with self.assertRaisesRegex(ValueError, "seed pair"):
                growth.link(final, early, seeds[::-1], "book")
            row.update(positions=1_000_000)
            with self.assertRaisesRegex(ValueError, "schedule"):
                growth.link(final, early, seeds, "book")
            row.update(positions=5_000_000)
            early["echo"][6371] = early["archive"][6371]
            with self.assertRaisesRegex(ValueError, "different trial"):
                growth.link(final, early, seeds, "book")
