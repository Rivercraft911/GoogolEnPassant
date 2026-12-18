"""Offline tests for two CUDA trainers sharing one device."""

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from benchmarks.training import rev2_dual as dual
from benchmarks.training import rev2_fleet as fleet
from benchmarks.training import rev2_modal as modal


class PairTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.jobs = {str(seed): dict(seed=seed, positions=5_000_000, stage="fleet", gpu="B200", mode="fewer_waits",
                                    variant="echo", size="blunder", snapshots=[]) for seed in (1, 2)}

    def test_pairs_only_differ_in_seed(self):
        self.assertEqual(dual.pair_jobs(self.jobs), {"1": self.jobs})
        for changed in (dict(mode="ordinary"), dict(seed=1), dict(positions=10_000_000), dict(variant="feedback")):
            with self.assertRaises(ValueError):
                dual.pair_jobs({"1": self.jobs["1"], "2": dict(self.jobs["2"], **changed)})
        with self.assertRaises(ValueError):
            dual.pair_jobs({"1": self.jobs["1"]})

    def test_partial_resume_keeps_pair_and_never_replaces_published_seed(self):
        dispatch, publish = Mock(), Mock()
        missing = {"2": self.jobs["2"]}
        dual.dispatch_pairs(dispatch, "fn", self.jobs, missing, {}, 2, 123, [], self.root, publish)
        self.assertEqual(dispatch.call_args.args[1], {"1": self.jobs})
        receive = dispatch.call_args.args[-1]
        results = {name: dict(lane=i, job=job) for i, (name, job) in enumerate(self.jobs.items())}
        receive("1", results)
        publish.assert_called_once_with("2", results["2"])
        for broken in ({"1": results["1"]}, {**results, "2": results["1"]}):
            with self.assertRaises(ValueError):
                receive("1", broken)

    def test_reservation_and_allocation_include_four_cores(self):
        regular = fleet.limit("B200", 2, 600, 3)
        cost = fleet.limit("B200", 2, 600, 3, dual=True)
        self.assertAlmostEqual(cost - regular, 2 * 605 * 2 * .0000131)
        with self.assertRaises(ValueError):
            fleet.limit("B200", 2, 600, regular, dual=True)
        m = Mock()
        modal.make_app(m, self.root, Mock(), dict(gpu="B200", workers=2), dual=True)
        fit = m.App.return_value.function.call_args_list[0]
        self.assertEqual(fit.kwargs["cpu"], (4., 4.))
        self.assertEqual(fit.kwargs["max_containers"], 2)
        with self.assertRaises(ValueError):
            modal.make_app(m, self.root, Mock(), probe_gpu="B200", dual=True)
        with self.assertRaises(ValueError):
            modal.make_app(m, self.root, Mock(), dict(gpu="B200", workers=2), dual=True, cuda_repeat=True)

    def test_stop_all_after_child_failure(self):
        first, second = Mock(), Mock()
        first.poll.return_value = 1
        second.poll.return_value = None
        with patch.object(dual.worker, "stage", return_value=self.root), \
                patch.object(dual.worker, "CACHE", self.root), \
                patch.object(dual.subprocess, "Popen", side_effect=[first, second]):
            with self.assertRaises(RuntimeError):
                dual.execute_pair(self.jobs, {}, time.time() + 200)
        first.wait.assert_called_once()
        second.kill.assert_called_once()
        second.wait.assert_called_once()

    def test_selection_requires_two_fresh_positive_results(self):
        pilot = self.root / "pilot"
        pilot.mkdir()
        dual.save(pilot / "result.json", {})
        folders = [self.root / s for s in ("first", "repeat")]
        for i, folder in enumerate(folders):
            folder.mkdir()
            seeds = [6395, 6396] if i else [6393, 6394]
            job = dict(seeds=seeds, gpu="B200", mode="fewer_waits", repeat=bool(i), cores=4)
            dual.save(folder / "request.json", dict(job=job, source="code", share_source="probe",
                                                    pilot=fleet.digest(pilot / "result.json")))
            group = dict(solo=dict(fits=[dict(size="blunder", seed=s) for s in seeds]))
            dual.save(folder / "result.json", dict(device="B200", job=job, elapsed_s=310,
                workers=[dict(device="B200", mlx="0.32.5", seed=s) for s in seeds],
                groups={"blunder": group}, results={"blunder": {"passed": True}}))

        def probe(root, dest, **options):
            if options.get("dual"):
                target = dest / "benchmarks/training/rev2_dual.py"
                target.parent.mkdir(parents=True)
                target.touch()
                return "dual"
            return "probe"

        args = pilot, "B200", "fewer_waits", self.jobs, "code", self.root
        with patch.object(fleet, "sources", side_effect=probe), \
                patch("benchmarks.training.rev2_cuda_share.comparison", return_value={"passed": True}) as compare:
            _, info = fleet.dual_calibration(folders, *args)
            self.assertEqual(len(info["trials"]), 2)
            with self.assertRaises(ValueError):
                fleet.dual_calibration([folders[0]] * 2, *args)
            compare.side_effect = [{"passed": True}, {"passed": False}]
            with self.assertRaises(ValueError):
                fleet.dual_calibration(folders, *args)

    def test_two_children_same_verified_stage_and_distinct_results(self):
        def spawn(cmd, cwd, env):
            lane = int(cmd[-1])
            self.assertEqual(env["MLX_PTX_CACHE_DIR"], str(self.root / f"ptx-{lane}"))
            inp = dual.read(Path(cwd) / f"in-{lane}.json")
            self.assertEqual(inp["inputs"], str(self.root))
            dual.save(Path(cwd) / f"out-{lane}.json", dict(lane=lane, job=inp["job"]))
            mock = Mock()
            mock.poll.return_value = 0
            return mock

        with patch.object(dual.worker, "stage", return_value=self.root) as stage, \
                patch.object(dual.worker, "CACHE", self.root), \
                patch.object(dual.worker, "artifacts", return_value=({}, {})), \
                patch.object(dual.subprocess, "Popen", side_effect=spawn):
            results = dual.execute_pair(self.jobs, {}, time.time() + 200)
        stage.assert_called_once()
        self.assertEqual([row["lane"] for row in results.values()], [0, 1])
        self.assertEqual(results["1"]["shared_seeds"], [1, 2])
        self.assertEqual(results["2"]["elapsed_s"], results["1"]["elapsed_s"])
