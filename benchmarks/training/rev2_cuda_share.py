"""Compare two independent Echo fits on one GPU, in sequence and concurrently."""

from contextlib import contextmanager
from functools import partial
from pathlib import Path
import math
import subprocess
import sys
import tempfile
import time

from benchmarks.data import rev2_labels as labels
from benchmarks.evaluation.rev2_matches import read, save
from benchmarks.models.rev2 import build
from benchmarks.training import rev2_worker as worker
from benchmarks.training.rev2 import load_inputs
from benchmarks.training.rev2_accel import MODES, parity, timed_fit
from benchmarks.training.rev2_cuda_host import env_for
from benchmarks.training.rev2_cuda_probe import stage, telemetry
from gep.training.scale_core import Trainer, run_steps


def schedule(repeat):
    """Counterbalance the first condition, by size and again across rentals."""
    runs = []
    for i, size in enumerate(("blunder", "book")):
        modes = ["solo", "shared"]
        if i != int(repeat):
            modes.reverse()
        runs.extend((size, mode) for mode in modes)
    return runs


def comparison(group):
    """Count both completed models, including the slower process in the shared condition."""
    solo, shared = group["solo"], group["shared"]
    for row in (solo, shared):
        if (len(row["fits"]) != 2 or not 0 < row["wall_s"] <= 600
                or any(not 0 < f["update_s"] <= f["fit_s"] <= row["wall_s"] for f in row["fits"])):
            raise ValueError("Incomplete measurements")
    if solo["wall_s"] < sum(x["fit_s"] for x in solo["fits"]):
        raise ValueError("Sequential fits overlap")
    if len({r["size"] for r in solo["fits"]}) != 1:
        raise ValueError("Both seeds must use the same size")
    seeds = set()
    changes = []
    for a, b in zip(solo["fits"], shared["fits"], strict=True):
        if (a["steps"] != 977 or a["positions"] != 500_000 or a["seed"] in seeds
                or any(a[k] != b[k] for k in ("steps", "positions", "seed", "size", "init", "params"))):
            raise ValueError("Changed job or seed")
        seeds.add(a["seed"])
        delta = b["dev"]["ce"] - a["dev"]["ce"]
        hits = (b["dev"]["hits"] - a["dev"]["hits"]) / 8192
        if not all(map(math.isfinite, (delta, hits))):
            raise ValueError("Nonfinite development results")
        changes.append(dict(same_weights=a["weights"] == b["weights"], ce_delta=delta, hit_delta=hits))
    speedup = solo["wall_s"] / shared["wall_s"]
    # Extra host cost and warmup must leave space for a real improvement.
    passed = speedup >= 1.15 and all(d["ce_delta"] <= .01 and d["hit_delta"] >= -.01 for d in changes)
    return dict(speedup=speedup, passed=passed, changes=changes)


def child(root, lane):
    import mlx.core as mx
    import numpy as np

    job = read(root / "job.json")
    check = lambda: worker.guard(job["until"])
    check()
    device = worker.gpu_device(job["gpu"])
    index = job["seeds"][lane]
    entry = read(root / "manifest.json")["shards"][0]
    teacher, keys = labels.bind(root / "bt4.json", [entry])
    if teacher != job["teacher"]:
        raise ValueError("Changed teacher")
    # The CUDA compiler's cache is local to this one rental. Give each worker
    # the normal tail shape and a full batch before timing either condition.
    refs = {size: parity(root, size) for size in ("blunder", "book")}
    save(root / f"ready-{lane}.json", dict(device=device, mlx=mx.__version__, parity=refs, seed=index))
    for line in sys.stdin:
        check()
        size, mode = line.strip().split("-")
        path = root / f"{size}-{mode}-{lane}"
        if mode == "warm":
            data = load_inputs(root / entry["file"], 500_000, .8, label_key=keys[0])
            order = mx.array(np.random.default_rng(6392).permutation(500_000)[:1312].astype(np.int32))
            t = Trainer("echo", 6392, 977, warmup=256, model_factory=partial(build, size, "echo"))
            loss = run_steps(t, data, order, 512, **MODES[job["mode"]])
            if t.step_number != 3:
                raise ValueError("Missing warmup")
            record = dict(loss=loss.tolist())
            del t, data, order
        else:
            mx.clear_cache()
            mx.reset_peak_memory()
            trial = dict(variant="echo", size=size, seed=index, positions=500_000, mode=job["mode"],
                         blend=.8, labels_sha256=teacher["labels_sha256"])
            start = time.process_time()
            record = timed_fit(root, path, trial, check)
            record.update(init=read(path / "model.json")["init"], seed=index,
                          cpu_s=time.process_time() - start)
        save(path.with_suffix(".json"), record)


@contextmanager
def processes(root):
    """Keep independent MLX states alive across alternated trials."""
    procs = []
    try:
        for lane in range(2):
            procs.append(subprocess.Popen(
                [sys.executable, "-B", "-u", "-m", "benchmarks.training.rev2_cuda_share", str(root), str(lane)],
                cwd=root, env=env_for("baseline", root), stdin=subprocess.PIPE, text=True))
        yield procs
    finally:
        for p in procs:
            p.stdin.close()
        for p in procs:
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def collect(procs, path, until):
    while not path.is_file():
        worker.guard(until - 10)
        for p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"Independent trainer exited {p.returncode}")
        time.sleep(.025)
    return read(path)


def benchmark(procs, root, size, mode, until):
    results = []
    with telemetry() as sample:
        start = time.monotonic()
        for lanes in ([(0, 1)] if mode == "shared" else [(0,), (1,)]):
            for lane in lanes:
                procs[lane].stdin.write(f"{size}-{mode}\n")
                procs[lane].stdin.flush()
            for lane in lanes:
                results.append(collect(procs, root / f"{size}-{mode}-{lane}.json", until))
        elapsed = time.monotonic() - start
        measured = sample(start)
    print(size, mode, round(elapsed, 2), measured, flush=True)
    return dict(fits=results, wall_s=elapsed, telemetry=measured)


def share_trial(job, inventory, until):
    import numpy as np

    started = time.monotonic()
    worker.guard(until)
    gpu = worker.gpu_device(job["gpu"])
    output = dict(job=job, device=gpu, groups={}, results={})
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, teacher, _ = stage(inventory, root)
        if teacher != job["teacher"]:
            raise ValueError("Changed teacher shard")
        save(root / "job.json", dict(job, until=until))
        (root / "ptx").mkdir()
        with processes(root) as procs:
            info = output["workers"] = [collect(procs, root / f"ready-{i}.json", until) for i in range(2)]
            if (any(r["device"] != gpu or r["mlx"] != info[0]["mlx"] for r in info)
                    or [r["seed"] for r in info] != job["seeds"]):
                raise ValueError("Worker mismatch")
            for size, mode in schedule(job["repeat"]):
                if size not in output["groups"]:
                    if time.time() + 185 > until:
                        break
                    group = output["groups"][size] = {}
                    warm = group["warm"] = benchmark(procs, root, size, "warm", until)
                    np.testing.assert_allclose(*(r["loss"] for r in warm["fits"]), atol=.003, rtol=.003)
                if until - time.time() < 85:
                    break
                try:
                    group[mode] = benchmark(procs, root, size, mode, until)
                except TimeoutError:
                    if not output["results"]:
                        raise
                    output["incomplete"] = size
                    break
                if "solo" in group and "shared" in group:
                    result = output["results"][size] = comparison(group)
                    print(size, result, flush=True)
        output["elapsed_s"] = time.monotonic() - started
    return output


if __name__ == "__main__":
    child(Path(sys.argv[1]), int(sys.argv[2]))
