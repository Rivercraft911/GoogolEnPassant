from pathlib import Path
import os
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from benchmarks.training import rev2_cuda_host as host
from benchmarks.training import rev2_modal as modal


class GraphTests(unittest.TestCase):
    def test_environment_is_isolated_and_math_options_unchanged(self):
        with patch.dict(os.environ, {"MLX_MAX_OPS_PER_BUFFER": "7", "MLX_ENABLE_TF32": "0"}):
            env = host.env_for("direct", Path("/opt"))
            self.assertEqual(env["MLX_USE_CUDA_GRAPHS"], "0")
            self.assertNotIn("MLX_MAX_OPS_PER_BUFFER", env)
            self.assertEqual(env["MLX_ENABLE_TF32"], "0")
            self.assertEqual(os.environ["MLX_MAX_OPS_PER_BUFFER"], "7")

    def test_resources_and_scope(self):
        m = Mock()
        modal.make_app(m, None, Mock(), probe_gpu="B200", host_cores=4)
        self.assertEqual(m.App.return_value.function.call_args.kwargs["cpu"], (4., 4.))
        with self.assertRaises(ValueError):
            modal.make_app(m, None, Mock(), host_cores=4)
        with tempfile.TemporaryDirectory() as tmp:
            modal.sources(modal.ROOT, Path(tmp), cuda_host=True)
            self.assertTrue((Path(tmp) / "benchmarks/training/rev2_cuda_host.py").is_file())

    def test_trial_disqualifies_changed_warmup(self):
        def run(args, *, cwd, **kwargs):
            name, task = args[-2:]
            row = dict(name=name, device="B200", task=task, init="init", telemetry={}, cpu_cores=2,
                       setup_s=1., warmup=[3.] if name == "direct" else [2.],
                       times=[.5 if name == "large" else 1.] * host.REPEATS)
            host.save(Path(cwd) / f"{name}-{task}.json", row)
            return Mock(returncode=0)

        with patch.object(host.worker, "gpu_device", return_value="B200"), \
                patch.object(host, "stage", return_value=(None, {}, None)), \
                patch.object(host.subprocess, "run", side_effect=run), patch("builtins.print"):
            report = host.host_trial(dict(teacher={}, gpu="B200"), {}, time.time() + 500)
        self.assertEqual(report["winner"], "large")
        self.assertIn("direct", report["failures"])
        self.assertEqual(set(report["fits"]), {"baseline", "large"})
