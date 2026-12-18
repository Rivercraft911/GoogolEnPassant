"""CPU checks on artificial mate lines, synthetic models and tiny keyed panels."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import mlx.core as mx
import numpy as np

from benchmarks.reporting import rev2_diagnostics as d
from benchmarks.evaluation.rev2_matches import digest, read, save


class Diagnostics(unittest.TestCase):
    def setUp(self):
        mx.set_default_device(mx.cpu)
        self.enterContext(redirect_stdout(StringIO()))
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.work / "v61"
        self.out = self.work / "diagnostics"
        self.book = self.root / "openings/blunder.json"
        self.book.parent.mkdir(parents=True)
        start = "e2e4 e7e5 f1c4 b8c6 d1h5 g8f6".split()
        lines = ["a2a3 a7a6 b2b3 b7b6 h2h3 h7h6".split() + start, ["c2c3", "a7a6"] + start]
        save(self.book, lines)
        self.pair = {}
        self.seed = 6211
        for arm in d.ARMS:
            folder = self.root / f"runs/confirm/blunder-{arm}-{self.seed}"
            folder.mkdir(parents=True)
            weights = folder / "model.safetensors"
            weights.write_bytes(arm.encode())
            predictions = folder / "predictions.npz"
            predictions.write_bytes(b"synthetic")
            meta = dict(weights_sha256=digest(weights), seed=self.seed, variant="echo", params=100,
                        positions=10000000, predictions_sha256=digest(predictions), mlx="test")
            save(folder / "model.json", meta)
            self.pair[arm] = folder, meta
        self.contract = self.work / "synthetic.json"
        self.spec = dict(backends={}, openings=dict(blunder=digest(self.book)))
        save(self.contract, self.spec)
        self.args = ["--work", str(self.work), "--out", str(self.out), "--contract", str(self.contract),
                     "--contract-sha256", digest(self.contract), "--size", "blunder", "--seed", str(self.seed)]
        self.enterContext(patch.object(d, "PAIRS", 1))
        self.enterContext(patch.object(d.matches, "DRAWS", 500))
        self.enterContext(patch.object(d.gate, "PANELS", {key: (4, .02) for key in d.gate.PANELS}))

    def verified_fixture(self):
        args = ([6211, 6212, 6213], self.book, [], "dev")
        self.enterContext(patch.object(d.gate, "inputs", return_value=args))
        self.enterContext(patch.object(d.gate, "locked_teacher", return_value={}))
        checks = self.enterContext(patch.object(d.gate, "check_fit"))
        self.enterContext(patch.object(d.comparison, "load", side_effect=lambda p: (read(p / "model.json"), 0, 0)))
        self.enterContext(patch.object(d.comparison, "check_match"))
        return checks

    def matches(self, seed=6211):
        def load(path):
            def choose(boards):
                return [b.parse_uci("h5f7") for b in boards]

            return choose, dict(metadata_sha256=digest(path.with_suffix(".json")), weights_sha256=digest(path))

        match = self.root / f"matches/confirm/blunder-{seed}"
        paths = [self.root / f"runs/confirm/blunder-{arm}-{seed}/model.safetensors" for arm in d.ARMS]
        with patch.object(d.matches, "load", load):
            d.matches.run(*paths, self.book, match)
        return match

    def test_singleton_replay_and_source_counts_resume(self):
        checks = self.verified_fixture()
        source = self.matches()
        before = digest(source / "summary.json")

        def model(weights):
            def predict(x, aux, moves, legal):
                self.assertEqual(len(x), 1)
                slots = [tuple(m) for m in np.asarray(moves)[0]]
                scores = np.zeros((1, len(slots)), dtype=np.float32)
                scores[0, slots.index((chess.H5, chess.F7))] = 2
                if "candidate" in weights.parent.name:
                    scores[0, slots.index((chess.H5, chess.G5))] = 2.125
                return mx.array(scores), None, None
            return predict

        with patch("benchmarks.training.rev2.load_model", side_effect=model) as loaded:
            d.main([*self.args, "--stage", "single"])
            self.assertEqual(loaded.call_count, 2)
            self.assertEqual(checks.call_count, 2)
            self.assertTrue(all(not call.kwargs["complete"] for call in checks.call_args_list))
            d.main([*self.args, "--stage", "single"])
            self.assertEqual(loaded.call_count, 2)
        result = read(self.out / "blunder/6211/single.json")
        self.assertEqual((result["decisions"], result["disagreements"]), (4, 2))
        row = result["audits"][0]
        self.assertEqual([x["ply"] for x in row["differences"]], [13, 9])
        self.assertEqual(row["counts"], {"candidate": 2, "archive": 2})
        self.assertEqual(row["max_gap"], .125)
        self.assertEqual(result["original"]["games"], 4)
        self.assertEqual(result["original"]["score"], .5)
        self.assertEqual({k: v["games"] for k, v in result["by_source"].items()}, {"policy": 2, "uniform": 2})
        self.assertEqual(digest(source / "summary.json"), before)
        block = self.out / "cache/single-blunder-6211/block-000000.json"
        payload = read(block)
        payload["details"]["differences"].clear()
        block.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "singleton block"):
            d.main([*self.args, "--stage", "single"])

    def test_disagreement_keeps_recorded_position_and_tie_breaking(self):
        line = ["e2e4", "e7e5", "g1f3"]
        game = dict(opening=0, opening_plies=0, candidate_white=False, line=line)
        seen = []

        def predict(arm, boards):
            b, = boards
            seen.append((arm, [m.uci() for m in b.move_stack]))
            return np.zeros((1, 4096)), [not b.turn]

        with patch.object(d, "predict", predict):
            row = d.singleton([game], {k: k for k in d.ARMS}, lambda: None)
        self.assertEqual(seen, [("archive", []), ("candidate", line[:1]), ("archive", line[:2])])
        self.assertEqual(row["differences"][0]["single"], "g1h3")
        self.assertEqual(row["differences"][0]["logit_gap"], 0.)

    def test_pooling_requires_the_frozen_pairs_and_books(self):
        self.verified_fixture()
        self.matches()
        with self.assertRaisesRegex(ValueError, "Seed"):
            d.verified(self.work, self.spec, "blunder", 6222, lambda: None)
        parent = self.root / "runs/confirm"
        for other in (6212, 6213):
            for arm, (folder, _) in self.pair.items():
                (parent / f"blunder-{arm}-{other}").symlink_to(folder)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            d.verified(self.work, self.spec, "blunder", None, lambda: None)
        self.book.write_text("[]")
        with self.assertRaisesRegex(ValueError, "digest"):
            d.main([*self.args, "--stage", "single"])
        self.contract.write_text("{}")
        with self.assertRaisesRegex(ValueError, "contract-sha256"):
            d.main([*self.args, "--stage", "quality"])

    def test_three_pair_summary_preserves_the_opening_as_sampling_unit(self):
        checks = self.verified_fixture()
        self.matches()
        for s in (6212, 6213):
            for arm, (parent, meta) in self.pair.items():
                folder = parent.parent / f"blunder-{arm}-{s}"
                folder.mkdir()
                model = folder / "model.safetensors"
                model.write_bytes(folder.name.encode())
                (folder / "predictions.npz").write_bytes(b"synthetic")
                save(folder / "model.json", dict(meta, seed=s, weights_sha256=digest(model)))
            self.matches(s)
        block = dict(counts=dict(candidate=2, archive=2), differences=[])
        with patch.object(d, "singleton", return_value=block), patch("benchmarks.training.rev2.load_model"):
            d.main([*self.args[:-2], "--stage", "single"])
        report = read(self.out / "blunder/pooled/single.json")
        self.assertEqual(checks.call_count, 6)
        self.assertTrue(all(call.kwargs["complete"] for call in checks.call_args_list))
        self.assertEqual(report["seeds"], [6211, 6212, 6213])
        self.assertEqual(report["original"]["games"], 12)
        self.assertEqual(report["original"]["opening_families"], 2)
        self.assertEqual(report["decisions"], 12)
        for source in report["by_source"].values():
            self.assertEqual(source["opening_families"], 1)
            self.assertEqual(source["games"], 6)

    def test_panel_overlap_keeps_seed_order_and_case_keys(self):
        def panel(solved):
            return {key: {i: i in solved for i in reversed(range(4))} for key in d.gate.PANELS}

        students = [panel([0, 2]), panel([0, 1, 2, 3])]
        common = panel([0, 1])
        common["puzzles"] = dict(sorted(common["puzzles"].items()))
        for metric in d.overlap(students, common).values():
            self.assertEqual(metric["new"], [1, 2])
            self.assertEqual(metric["lost"], [1, 0])
            self.assertEqual(metric["both"], [1, 2])
            self.assertEqual(metric["neither"], [1, 0])
            self.assertEqual(metric["new_for_every_seed"], 1)
            self.assertEqual(metric["lost_for_every_seed"], 0)
            self.assertEqual(metric["by_seed"], [0., .5])
            self.assertEqual(metric["change"], .25)
        students[1]["wins"][8] = students[1]["wins"].pop(0)
        with self.assertRaisesRegex(ValueError, "case IDs"):
            d.overlap(students, common)

    def test_reuse_l1_run_and_replay_both_panels(self):
        self.verified_fixture()
        weights = self.work / "v23/kilroy/weights.safetensors"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"l1")
        self.enterContext(patch.object(d.matches, "L1", digest(weights)))
        folder = self.root / "guards/confirm"
        folder.mkdir(parents=True)
        report = folder / "blunder-candidate-6211.json"
        save(report, dict(weights_sha256=self.pair["candidate"][1]["weights_sha256"]))
        flags = {k: {i: i == 0 for i in range(4)} for k in d.gate.PANELS}

        def reference(work, model, path):
            save(path, dict(weights_sha256=digest(model), summary={"synthetic": True}))

        with patch.object(d.panels, "score", side_effect=reference) as score, \
                patch.object(d.replay, "validate", return_value=flags) as replay:
            d.main([*self.args, "--stage", "panels"])
            d.main([*self.args, "--stage", "panels"])
            score.assert_called_once()
            self.assertEqual(replay.call_count, 4)
            report.write_text('{"weights_sha256":"other"}')
            with self.assertRaisesRegex(ValueError, "different fit"):
                d.main([*self.args, "--stage", "panels"])


if __name__ == "__main__":
    unittest.main()
