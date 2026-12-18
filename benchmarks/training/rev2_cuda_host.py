"""Profile launch overhead across CUDA graph sizes in isolated MLX processes."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import mlx.core as mx
import numpy as np

from benchmarks.data import rev2_labels as labels
from benchmarks.evaluation.rev2_matches import read, save
from benchmarks.training import rev2_worker as worker
from benchmarks.training.rev2 import fingerprint, load_inputs
from benchmarks.training.rev2_accel import MODES, check_resume, new, parity, timed_fit
from benchmarks.training.rev2_cuda_probe import DRAWS, REPEATS, ratios, shortlist, stage, telemetry
from gep.training.scale_core import run_steps


SETTINGS = {
    "baseline": {},
    "small": dict(MLX_MAX_OPS_PER_BUFFER="32", MLX_MAX_MB_PER_BUFFER="400"),
    "large": dict(MLX_MAX_OPS_PER_BUFFER="384", MLX_MAX_MB_PER_BUFFER="3072"),
    "direct": dict(MLX_USE_CUDA_GRAPHS="0"),
}


def env_for(name, root):
    result = os.environ.copy()
    for options in SETTINGS.values():
        for key in options:
            result.pop(key, None)
    result.update(SETTINGS[name], MLX_PTX_CACHE_DIR=str(root / "ptx"), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    return result


def child(inputs, name, task):
    started = time.monotonic()
    job = read(inputs / "job.json")
    row = read(inputs / "manifest.json")["shards"][0]
    check = lambda: worker.guard(job["until"])
    check()
    gpu = worker.gpu_device(job["gpu"])
    for k, v in SETTINGS[name].items():
        if os.getenv(k) != v:
            raise ValueError("Backend variables changed")
    teacher, keys = labels.bind(inputs / "bt4.json", [row])
    if teacher != job["teacher"]:
        raise ValueError("Changed labels")
    result = dict(device=gpu, name=name, task=task, settings=SETTINGS[name], mlx=mx.__version__)
    data = load_inputs(inputs / row["file"], 500_000, .8, label_key=keys[0])
    order = mx.array(np.random.default_rng(64127).permutation(500_000).astype(np.int32))
    mx.eval(data, order)
    parity_results = {size: parity(inputs, size) for size in ("blunder", "book")}
    options = MODES[job["mode"]]
    t = new("echo")
    result["init"] = fingerprint(t.params["weights"])
    cold = run_steps(t, data, order[:8*512+288], 512, **options)
    result.update(parity=parity_results, warmup=cold.tolist(), setup_s=time.monotonic() - started)
    check()
    with telemetry() as sample:
        if task == "screen":
            times = []
            start = time.monotonic()
            cpu = time.process_time()
            for i in range(REPEATS):
                check()
                ids = order[8192+i*DRAWS:8192+(i+1)*DRAWS]
                then = time.monotonic()
                run_steps(t, data, ids, 512, **options)
                times.append(time.monotonic() - then)
            if t.step_number != 9 + REPEATS * DRAWS // 512:
                raise ValueError("Missing training updates")
            result.update(times=times, telemetry=sample(start), cpu_cores=(time.process_time()-cpu)/sum(times))
        else:
            result["resume"] = check_resume(data, order, inputs, check)
            del t, data
            fits = {}
            for size in (("blunder", "book") if task == "first" else ("book", "blunder")):
                if job["until"] - time.time() < 60:
                    break
                mx.clear_cache()
                mx.reset_peak_memory()
                trial = dict(variant="echo", size=size, seed=6392, positions=500_000, mode=job["mode"],
                             blend=.8, labels_sha256=teacher["labels_sha256"])
                out = inputs / f"{name}-{size}-{task}"
                start = time.monotonic()
                cpu = time.process_time()
                f = timed_fit(inputs, out, trial, check)
                f.update(telemetry=sample(start), cpu_cores=(time.process_time()-cpu)/f["fit_s"],
                         init=read(out / "model.json")["init"])
                fits[size] = f
                print("Complete", name, size, round(f["fit_s"], 2), f["telemetry"], flush=True)
            result["fits"] = fits
    result["elapsed_s"] = time.monotonic() - started
    save(inputs / f"{name}-{task}.json", result)


def host_trial(job, inventory, until):
    """Fresh processes leave MLX's cached environment untouched. Reuse local PTX files."""
    started = time.monotonic()
    worker.guard(until)
    gpu = worker.gpu_device(job["gpu"])
    result = dict(job=job, device=gpu, screens={}, failures={}, fits={})
    with tempfile.TemporaryDirectory() as tmp:
        inputs = Path(tmp)
        _, meta, _ = stage(inventory, inputs)
        if meta != job["teacher"]:
            raise ValueError("Incorrect probe label manifest")
        save(inputs / "job.json", dict(job, until=until))
        (inputs / "ptx").mkdir()

        def run(name, task):
            worker.guard(until)
            process = subprocess.run([sys.executable, "-B", "-u", "-m", "benchmarks.training.rev2_cuda_host",
                                      str(inputs), name, task], cwd=tmp, env=env_for(name, inputs),
                                     timeout=max(.1, until - time.time() - 15))
            if process.returncode != 0:
                raise RuntimeError(f"Process exited with {process.returncode}")
            row = read(inputs / f"{name}-{task}.json")
            base = result["screens"].get("baseline", row)
            if row["init"] != base["init"] or row["device"] != gpu:
                raise ValueError("Changed initial weights or GPU")
            np.testing.assert_allclose(row["warmup"], base["warmup"], atol=.003, rtol=.003)
            return row

        for name in SETTINGS:
            if until - time.time() < 85:
                break
            try:
                row = run(name, "screen")
                result["screens"][name] = row
                print("Profile", name, row["setup_s"], row["times"], row["telemetry"], row["cpu_cores"],
                      flush=True)
            except Exception as error:
                if name == "baseline":
                    raise
                result["failures"][name] = str(error)[:300]
        result["estimates"] = ratios({k: v["times"] for k, v in result["screens"].items()})
        winner = result["winner"] = shortlist(result["estimates"])
        print("Host timings", result["estimates"], flush=True)
        for name, task in [(winner, "first"), ("baseline", "second")]:
            if name and until - time.time() > 110:
                result["fits"][name] = run(name, task)
        result["elapsed_s"] = time.monotonic() - started
    return result


if __name__ == "__main__":
    child(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
