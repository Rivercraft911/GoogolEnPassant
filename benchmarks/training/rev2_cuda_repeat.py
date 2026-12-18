"""Repeat a nominated GPU implementation with a new seed and reversed fit order."""

from pathlib import Path
import tempfile
import time

import mlx.core as mx
import numpy as np

from benchmarks.evaluation.rev2_matches import read
from benchmarks.models.rev2 import SPRINT
from benchmarks.training import rev2_worker as worker
from benchmarks.training.rev2 import fingerprint, load_inputs
from benchmarks.training.rev2_accel import MODES, new, timed_fit
from benchmarks.training.rev2_cuda_ops import implementation
from benchmarks.training.rev2_cuda_probe import check_relative, screen, stage, telemetry
from gep.training.scale_core import run_steps


def variants(source, key, mode, winner, check, until):
    """Verify common weights and actual warmup losses on each distinct graph."""
    data = load_inputs(source, 500_000, .8, label_key=key)
    order = mx.array(np.random.default_rng(640231).permutation(500_000).astype(np.int32))
    mx.eval(data, order)
    result = {}
    for name in SPRINT:
        if until - time.time() < 65:
            break
        init, curve = None, None
        for method in ("baseline", winner):
            check()
            with implementation(method):
                trainer = new(name)
                signature = fingerprint(trainer.params["weights"])
                first = run_steps(trainer, data, order[:8*512+288], 512, **MODES[mode])
                if trainer.step_number != 9 or not np.isfinite(first).all():
                    raise ValueError("Short graph check failed")
                if method == "baseline":
                    init, curve = signature, first
                else:
                    if init != signature:
                        raise ValueError("Different initialization")
                    change = float(np.max(np.abs(curve - first)))
                    result[name] = dict(init=init, max_loss_change=change,
                                        passed=bool(np.allclose(first, curve, atol=.003, rtol=.003)))
            del trainer
        print("Variant", name, result[name]["max_loss_change"], flush=True)
    return result


def repeat(job, inventory, until):
    started = time.monotonic()

    def check():
        worker.guard(until)

    check()
    device = worker.gpu_device(job["gpu"])
    method = job["implementation"]
    if job["seed"] != 6391 or method == "baseline":
        raise ValueError("Expected the independent kernel check")
    with tempfile.TemporaryDirectory() as tmp, telemetry() as sample:
        inputs = Path(tmp)
        source, meta, key = stage(inventory, inputs)
        if meta != job["teacher"]:
            raise ValueError("Different teacher for replication")
        if "relative" in method:
            check_relative()
        report = screen(inputs, inputs, key, source, job["mode"], check, sample, ("baseline", method))
        if method not in report["estimates"]:
            raise ValueError(report["failures"])
        fits = {}
        for size in ("blunder", "book"):
            names = [method, "baseline"] if size == "blunder" else ["baseline", method]
            for name in names:
                check()
                mx.clear_cache()
                mx.reset_peak_memory()
                with implementation(name):
                    trial = dict(variant="echo", size=size, seed=job["seed"], positions=500_000,
                                 mode=job["mode"], blend=.8, labels_sha256=meta["labels_sha256"])
                    out = inputs / (size + "-" + name)
                    t = time.monotonic()
                    row = timed_fit(inputs, out, trial, check)
                    row.update(telemetry=sample(t), init=read(out / "model.json")["init"])
                    fits.setdefault(size, {})[name] = row
                    print("Complete", size, name, row["fit_s"], row["dev"], flush=True)
        details = variants(source, key, job["mode"], method, check, until)
        check()
        return dict(job=job, device=device, mlx=mx.__version__, elapsed_s=time.monotonic() - started,
                    screen=report, fits=fits, variants=details)


def accelerated(job, inventory, until):
    """Run all arms on a worker under the exact implementation verified above."""
    with implementation(job["implementation"]):
        return worker.gpu(job, inventory, until)
