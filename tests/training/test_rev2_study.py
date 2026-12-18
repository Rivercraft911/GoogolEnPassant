from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import rev2_study as study


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))

    def test_dry_and_missing_teacher_never_launch_a_partial_pair(self):
        args = ["--study", "teacher", "--size", "book", "--work", str(self.root)]
        with patch.object(study, "prepare", return_value=({"ready": False}, None, {}, None)), \
                patch.object(study, "train") as fit:
            study.main(args)
            with self.assertRaises(SystemExit), patch("sys.stderr", StringIO()):
                study.main(args + ["--execute", "fit"])
            fit.assert_not_called()
        with self.assertRaises(ValueError):
            study.recipe("regret", {}, self.root)
        self.assertNotIn("label_manifest", study.recipe("l1_student", {}, self.root))
        self.assertFalse((self.root / "v63").exists())

    def test_controls_and_order(self):
        labels = dict(labels_sha256="labels")
        info = dict(study="regret", arms=study.EXPERIMENTS["regret"][0], size="blunder",
                    teacher=labels, required="file", seeds=[1, 2])
        with patch.object(study, "fit") as fit, patch.object(mx, "set_default_device"), \
                patch.object(mx, "set_cache_limit"), patch.object(study, "trainer_lock"):
            study.train(self.root, info, self.root, {}, lambda: None)
        calls = [c.kwargs for c in fit.call_args_list]
        self.assertEqual([r["auxiliary"] for r in calls], ["none", "regret", "regret_shuffled",
                                                            "regret_shuffled", "regret", "none"])
        self.assertTrue(all(r["labels_sha256"] == "labels" for r in calls))
        self.assertEqual([r["seed"] for r in calls], [1, 1, 1, 2, 2, 2])

    def test_transfer_resamples_whole_families_and_preserves_uncertainty(self):
        folders, reports = [], []
        games = [dict(candidate_white=(i % 2 == 0), result=s) for i, s in enumerate(
                 ["1-0", "0-1", "1/2-1/2", "1-0", "*", "0-1"])]
        for i in (1, 2):
            folder = self.root / str(i)
            folder.mkdir()
            path = folder / "block-000000.json"
            save(path, dict(games=games))
            reports.append(dict(blocks_sha256={path.name: digest(path)}, observed_score_bounds=[1.75/3, .75]))
            folders.append(folder)
        a = study.opening_scores(folders, dict(by_run=reports))
        b = np.full(a.shape, .5)
        report = study.paired_gain(a, b, ["a", "a", "b"])
        self.assertEqual(report["grouped"]["families"], 2)
        np.testing.assert_allclose(report["bounds"], [1/12, .25])
        inverse = study.paired_gain(b, a, ["a", "a", "b"])
        np.testing.assert_allclose(inverse["bounds"], [-.25, -1/12])
        with self.assertRaises(ValueError):
            study.paired_gain(a, b[:1], ["a", "a", "b"])

    def test_forecast_game_roster_checks_all_controls(self):
        arms = study.EXPERIMENTS["forecast"][0]
        parent = self.root / "parent"
        parent.write_bytes(b"parent")
        info = dict(size="book", study="forecast", arms=arms, positions=4091, forecast_sha256="panel",
                    batch=64, rate=.00003)
        for arm in arms:
            folder = self.root / f"book-{arm}-6331"
            folder.mkdir()
            file = folder / "model.safetensors"
            file.write_bytes(arm.encode())
            save(folder / "model.json", dict(info, seed=6331, variant="echo", inference="rev2", passes=2,
                 mlx=mx.__version__, arm="future_" + arm, optimizer="adam", precision="fp32", steps=64,
                 order="shared", parent=dict(weights_sha256=digest(parent)), weights_sha256=digest(file)))
        args = self.root, info, self.root, {"parent": parent}, 6331
        self.assertCountEqual(study.players(*args), [*arms, "parent"])
        path = self.root / "book-shuffled-6331/model.json"
        row = read(path)
        path.unlink()
        save(path, dict(row, order="changed"))
        with self.assertRaisesRegex(ValueError, "shuffle"):
            study.players(*args)
