import os
from pathlib import Path
from unittest import TestCase, skipUnless

from benchmarks.reporting import v64_replay as study


class ReplayTests(TestCase):
    def test_costs_count_all_reads(self):
        shards = [dict(sha256=str(i), rows=10, bytes=i+11, preparation_s=3) for i in range(6)]
        row = dict(shards=shards, curve=[dict(train_s=10)]*6, positions=60)
        fresh = study.resources(row, shards, 2)
        small = dict(row, shards=shards[:2]*3, fresh_positions=20)
        replay = study.resources(small, shards, 2)
        self.assertEqual(fresh["normalized_s"], 48)
        self.assertEqual(replay["train_s"], 60)
        self.assertEqual(replay["normalized_s"], 36)
        self.assertEqual(replay["cache_bytes"], 23)
        self.assertEqual(replay["input_bytes"], 69)
        with self.assertRaises(ValueError):
            study.resources(dict(small, fresh_positions=60), shards, 2)
        with self.assertRaises(ValueError):
            study.resources(row, shards, 0)

    def test_all_four_limits_are_strict(self):
        direct = dict(attempted=640, grouped=dict(families=320, paired_bootstrap_95pct=[.471, .531]))
        stats = {k: dict(ci95=[0, 0]) for k in ("puzzles", "draws", "wins")}
        self.assertTrue(study.screen(direct, stats)["eligible_for_confirmation"])
        for k in stats:
            case = {**stats, k: dict(ci95=[-.01 if k == "puzzles" else -.02, 0])}
            self.assertFalse(study.screen(direct, case)["eligible_for_confirmation"])
        direct["grouped"]["paired_bootstrap_95pct"][0] = .47
        self.assertFalse(study.screen(direct, stats)["eligible_for_confirmation"])
        with self.assertRaises(ValueError):
            study.screen(dict(direct, attempted=192), stats)

    @skipUnless(os.getenv("V64_REPLAY_WORK"), "Set V64_REPLAY_WORK to replay all games and panels")
    def test_finished_run(self):
        work = Path(os.environ["V64_REPLAY_WORK"]).resolve()
        saved = study.matches.read(work/"v64/scale-eval/book-6411-replay.json")
        self.assertEqual(study.run(work), saved)
        self.assertEqual(saved["costs"]["replay"]["distinct"], 10_000_000)
        self.assertEqual(saved["costs"]["control"]["distinct"], 30_000_000)
