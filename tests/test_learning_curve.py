import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
try:
    import learning_curve as curve
finally:
    sys.path.pop(0)


class LearningCurveTests(unittest.TestCase):
    cfg = dict(batch=1024, rows=500000, warmup=500, target=10000000, steps=9780)

    def test_schedule_and_short_batches(self):
        for seen, count in [(0, 0), (65536, 64), (500000, 489), (501024, 490),
                            (1000000, 978), (10000000, 9780)]:
            self.assertEqual(curve.updates(seen, self.cfg), count)
        self.assertEqual(curve.next_lr(489, self.cfg), ("warmup", .978))
        self.assertEqual(curve.next_lr(500, self.cfg), ("flat", 1.))
        self.assertEqual(curve.next_lr(7335, self.cfg), ("decay", 1.))
        self.assertEqual(curve.next_lr(9780, self.cfg), ("done", None))

    def run_folder(self, name, digest="abc"):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (tmp / "config.json").write_text(json.dumps(dict(self.cfg, arms=[name])))
        (tmp / "dev-500000.json").write_text(json.dumps(
            dict(arms={name: dict(n=32768, accuracy=.375)}, sha256=dict(boards=digest))))
        log = [dict(time="2026-12-16T14:00:00-0600", event="start"),
               dict(time="2026-12-16T14:05:00-0600", event="update", arm=name, seen=500000),
               dict(time="2026-12-16T14:05:00-0600", event="checkpoint", arm=name,
                    seen=500000, step=489)]
        (tmp / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log) + '{"in_flight"')
        return tmp

    def test_overlapping_workers_and_completed_pilot(self):
        a, b = self.run_folder("train"), self.run_folder("pilot")
        result = curve.snapshot([a], [b])
        self.assertEqual(result["examples_left"], 9500000)
        self.assertEqual(result["pace"], [dict(minutes=5, examples_s=3333, hours_left=.79)])
        self.assertEqual(result["players"]["train"]["scores"], {500000: .375})
        self.assertEqual(result["players"]["pilot"]["saved"], 500000)
        with self.assertRaisesRegex(ValueError, "Duplicate arm"):
            curve.snapshot([a, a])
        with self.assertRaisesRegex(ValueError, "Development sets differ"):
            curve.snapshot([a, self.run_folder("other", "def")])

    def test_resume_discards_unsaved_progress(self):
        events = [(1, "a", 500000), (2, "b", 200000), (3, "a", 532768), (4, "a", 500000)]
        self.assertEqual(curve.progress_at(events, 3), {"a": 532768, "b": 200000})
        self.assertEqual(curve.progress_at(events, 4), {"a": 500000, "b": 200000})
