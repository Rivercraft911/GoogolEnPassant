"""Single-device update comparison, isolated from the calibrated study worker."""

from contextlib import contextmanager
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile
from threading import Thread
import time

import mlx.core as mx
import numpy as np

from benchmarks.data import rev2_labels as labels
from benchmarks.evaluation.rev2_matches import read
from benchmarks.training import rev2_worker as worker
from benchmarks.training.rev2 import fingerprint, load_inputs
from benchmarks.training.rev2_accel import MODES, check_resume, new, parity, timed_fit
from benchmarks.training.rev2_cuda_ops import implementation
from benchmarks.training.rev2_cuda_relative import relative
from gep.training.scale_core import run_steps


METHODS = ("baseline", "muon", "relative", "expanded", "relative+muon", "expanded+muon")
REPEATS = 5
DRAWS = 64 * 512


@contextmanager
def telemetry():
    """Sample busy time, memory interface activity and board power outside the step."""
    proc = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,power.draw",
                             "--format=csv,noheader,nounits", "--loop-ms=250"],
                            text=True, stdout=subprocess.PIPE)
    records = []

    def sample():
        for line in proc.stdout:
            try:
                values = [float(v) for v in line.split(",")]
                if len(values) == 3 and all(map(math.isfinite, values)):
                    records.append((time.monotonic(), values))
            except ValueError:
                continue

    def report(start):
        readings = [v for t, v in records if t >= start]
        if not readings:
            return None
        gpu, mem, power = np.mean(readings, axis=0).tolist()
        return dict(samples=len(readings), busy_pct=gpu, memory_busy_pct=mem, watts=power)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield report
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        thread.join(timeout=2)
        proc.stdout.close()


def check_relative(lookup=relative):
    """Compare compiled forward and adjoint with exact dyadic sums in both training dtypes."""
    @mx.compile
    def step(table, dy):
        (out,), (dx,) = mx.vjp(lookup, [table], [dy])
        return out, dx

    rng = np.random.default_rng(640121)
    q, k = np.indices((64, 64))
    offset = (112 + 15 * (q // 8 - k // 8) + q % 8 - k % 8).reshape(-1)
    for dtype in (mx.float32, mx.bfloat16):
        def values(n):
            x = rng.integers(-128, 128, (3, n, 6)).astype(np.float32) / 64
            return mx.array(x).astype(dtype).transpose(0, 2, 1)
        table, dy = values(225), values(4096)
        out, dx = step(table, dy)
        expected = np.asarray(table.astype(mx.float32))[..., offset]
        weights = np.asarray(dy.astype(mx.float32))
        adjoint = np.stack([weights[..., offset == j].sum(-1) for j in range(225)], axis=-1)
        rounded = mx.array(adjoint).astype(dtype).astype(mx.float32)
        np.testing.assert_array_equal(np.asarray(out.astype(mx.float32)), expected)
        np.testing.assert_array_equal(np.asarray(dx.astype(mx.float32)), np.asarray(rounded))


def ratios(timing):
    if not timing or any(len(v) != REPEATS or not all(math.isfinite(t) and t > 0 for t in v)
                         for v in timing.values()):
        raise ValueError("Expected five complete finite timings per surviving method")
    result = {}
    for k, trials in timing.items():
        relative_times = [t / b for t, b in zip(trials, timing["baseline"], strict=True)]
        result[k] = dict(median_s=median(trials), median_ratio=median(relative_times),
                         faster=sum(r < 1. for r in relative_times), rows_s=DRAWS / median(trials))
    return result


def shortlist(numbers):
    fast = [k for k, v in numbers.items() if k != "baseline" and v["faster"] >= 4
            and v["median_ratio"] <= .95]
    return min(fast, key=lambda k: numbers[k]["median_ratio"], default=None)


def stage(inventory, folder):
    for name in ("dev.npz", "manifest.json", "reference.safetensors", "reference.npz",
                 "book-reference.safetensors", "book-reference.npz", "bt4-00.npz", "bt4.json"):
        shutil.copyfile(worker.verified(inventory, name), folder / name)
    shard = read(folder / "manifest.json")["shards"][0]
    src = worker.unpack_shard(inventory, folder, 0, shard)
    meta, keys = labels.bind(folder / "bt4.json", [shard])
    if shard["rows"] != 500_000:
        raise ValueError("Expected a complete first shard")
    return src, meta, keys[0]


def screen(inputs, out, key, source, mode, check, sample, methods=METHODS):
    data = load_inputs(source, 500_000, .8, label_key=key)
    order = mx.array(np.random.default_rng(640121).permutation(500_000).astype(np.int32))
    mx.eval(order, data)
    rows, trainers, failures = {}, {}, {}
    cold_reference = None
    options = MODES[mode]
    for name in methods:
        check()
        start = time.monotonic()
        print("Preparing", name, flush=True)
        try:
            if name == "relative":
                check_relative()
            if name == "relative+muon" and "relative" in failures:
                raise ValueError("Relative kernel did not pass")
            with implementation(name):
                parities = {s: parity(inputs, s) for s in ("blunder", "book")}
                trainer = new("echo")
                initial = fingerprint(trainer.params["weights"])
                # Exercise the same partial batch shape as real training.
                losses = run_steps(trainer, data, order[:8*512+288], 512, **options)
                if name == "baseline":
                    cold_reference = losses
                if initial != rows.get("baseline", {}).get("init", initial):
                    raise ValueError("Different initial parameters")
                np.testing.assert_allclose(losses, cold_reference, atol=.003, rtol=.003)
                trainers[name] = trainer
                rows[name] = dict(parity=parities, init=initial, cold_s=time.monotonic() - start,
                                  max_loss_change=float(np.max(np.abs(cold_reference - losses))))
                print("Ready", name, rows[name]["cold_s"], rows[name]["max_loss_change"], flush=True)
        except Exception as exc:
            if name == "baseline":
                raise
            failures[name] = str(exc)[:850]
            print("Skipped", name, failures[name], flush=True)

    times = {k: [] for k in trainers}
    names = list(trainers)
    generator = np.random.default_rng(640122)
    samples = {k: [] for k in names}
    for i in range(REPEATS):
        part = order[8192+i*DRAWS:8192+(i+1)*DRAWS]
        for k in generator.permutation(names).tolist():
            check()
            with implementation(k):
                start = time.monotonic()
                run_steps(trainers[k], data, part, 512, **options)
                times[k].append(time.monotonic() - start)
                samples[k].append(sample(start))
        print("Measured", i + 1, {k: round(times[k][-1], 4) for k in names}, flush=True)
    for name, trainer in trainers.items():
        if trainer.step_number != 9 + REPEATS * (DRAWS // 512):
            raise ValueError("Wrong number of updates")
    estimates = ratios(times)
    winner = shortlist(estimates)
    if winner:
        with implementation(winner):
            resume = check_resume(data, order, out, check)
    else:
        resume = None
    return dict(timings=times, estimates=estimates, diagnostics=rows, failures=failures,
                telemetry=samples, winner=winner, resume_max_error=resume)


def profile(job, inventory, until):
    """Screen warmed steps, then run whole matched shards in opposite orders by size."""
    start = time.monotonic()
    check = lambda: worker.guard(until)
    check()
    device = worker.gpu_device(job["gpu"])
    with tempfile.TemporaryDirectory() as tmp, telemetry() as sample:
        inputs = Path(tmp)
        source, meta, key = stage(inventory, inputs)
        if meta != job["teacher"]:
            raise ValueError("The label manifest differs from the requested comparison")
        check()
        result = screen(inputs, inputs, key, source, job["mode"], check, sample)
        fits = {}
        winner = result["winner"]
        print("Screen", result["estimates"], winner, flush=True)
        if winner:
            for size in ("blunder", "book"):
                names = ["baseline", winner] if size == "blunder" else [winner, "baseline"]
                for name in names:
                    check()
                    if until - time.time() < 60:
                        break
                    mx.clear_cache()
                    mx.reset_peak_memory()
                    with implementation(name):
                        trial = dict(variant="echo", size=size, seed=6390, positions=500_000,
                                     mode=job["mode"], blend=.8, labels_sha256=meta["labels_sha256"])
                        dest = inputs / (size + "-" + name)
                        t = time.monotonic()
                        row = timed_fit(inputs, dest, trial, check)
                        row.update(telemetry=sample(t), init=read(dest / "model.json")["init"])
                        fits.setdefault(size, {})[name] = row
                        print("Finished", size, name, row["fit_s"], row["dev"], flush=True)
        check()
        return dict(job=job, device=device, mlx=mx.__version__, elapsed_s=time.monotonic() - start,
                    screen=result, fits=fits)
