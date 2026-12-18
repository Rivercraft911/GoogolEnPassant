"""Fit two independent seeds of one recipe on a single calibrated CUDA device."""

from pathlib import Path
import os
import subprocess
import sys
import tempfile
import time

from benchmarks.evaluation.rev2_matches import read, save
from benchmarks.training import rev2_worker as worker


def pair_jobs(jobs):
    """Keep each pair fixed across partial publication and resume."""
    items = list(jobs.items())
    if not items or len(items) % 2:
        raise ValueError("Supply adjacent pairs of seeds")
    pairs = {}
    for i in range(0, len(items), 2):
        (name, a), (_, b) = items[i:i + 2]
        if (a["seed"] == b["seed"] or dict(a, seed=b["seed"]) != b
                or a["stage"] != "fleet" or "implementation" in a):
            raise ValueError("A pair must differ only in seed and use the calibrated trainer")
        pairs[name] = dict(items[i:i + 2])
    return pairs


def dispatch_pairs(dispatch, function, jobs, missing, inventory, workers, until, stops, models, publish):
    """An interrupted publication replays both lanes but preserves the verified result."""
    tasks = {k: v for k, v in pair_jobs(jobs).items() if v.keys() & missing.keys()}

    def receive(key, results):
        if results.keys() != tasks[key].keys():
            raise ValueError("Missing shared GPU result")
        for index, (name, job) in enumerate(tasks[key].items()):
            result = results[name]
            if result["job"] != job or result["lane"] != index:
                raise ValueError("Mismatched shared GPU job")
        for name in tasks[key]:
            if name in missing:
                publish(name, results[name])

    return dispatch(function, tasks, inventory, workers, until, stops, models, receive)


def child(root, lane):
    """No global MLX state, model, tensor, optimizer or RNG is shared between processes."""
    import mlx.core as mx
    from benchmarks.training.rev2_accel import timed_fit
    start = time.monotonic()
    task = read(root / f"in-{lane}.json")
    job = task["job"]
    check = lambda: worker.guard(task["until"])
    check()
    device = worker.gpu_device(job["gpu"])
    mx.reset_peak_memory()
    metrics = timed_fit(Path(task["inputs"]), root / str(lane), job, check)
    check()
    save(root / f"out-{lane}.json", dict(job=job, device=device, mlx=mx.__version__, lane=lane, metrics=metrics,
                                         process_s=time.monotonic() - start))


def execute_pair(jobs, inventory, until):
    """Single decompression pass, fixed 2-process limit and one shared deadline."""
    worker.guard(until)
    start = time.monotonic()
    if len(pair_jobs(jobs)) != 1:
        raise ValueError("Only two tasks per GPU")
    recipe = next(iter(jobs.values()))
    count = {5_000_000: 10, 10_000_000: 20}[recipe["positions"]]
    inputs = worker.stage(inventory, count, until, label_sha=recipe.get("labels_sha256"))
    setup = time.monotonic() - start
    procs = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        try:
            for lane, job in enumerate(jobs.values()):
                worker.guard(until)
                # Each lane reuses its own kernel cache across consecutive pairs.
                cache = worker.CACHE / f"ptx-{lane}"
                cache.mkdir(exist_ok=True, parents=True)
                save(root / f"in-{lane}.json", dict(job=job, until=until, inputs=str(inputs)))
                env = dict(os.environ, MLX_PTX_CACHE_DIR=str(cache), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
                procs.append(subprocess.Popen([sys.executable, "-B", "-u", "-m", "benchmarks.training.rev2_dual",
                                               str(root), str(lane)], cwd=tmp, env=env))
            while True:
                worker.guard(until)
                codes = [p.poll() for p in procs]
                if any(code for code in codes):
                    raise RuntimeError(f"Training subprocesses returned {codes}")
                if all(code is not None for code in codes):
                    break
                time.sleep(.25)
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                p.wait()
        results = {}
        for lane, (name, job) in enumerate(jobs.items()):
            row = read(root / f"out-{lane}.json")
            files, snapshots = worker.artifacts(root / str(lane), job["snapshots"])
            results[name] = dict(row, files=files, snapshots=snapshots)
        worker.guard(until)
        elapsed = time.monotonic() - start
        for result in results.values():
            result.update(elapsed_s=elapsed, setup_s=setup, shared_seeds=[v["seed"] for v in jobs.values()])
        return results


if __name__ == "__main__":
    child(Path(sys.argv[1]), int(sys.argv[2]))
