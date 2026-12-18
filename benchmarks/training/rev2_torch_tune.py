"""Factorial CUDA graph test of activation, attention and position-bias implementations."""

from contextlib import contextmanager
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np


REFERENCE = "reference+baseline"
REPEATS = 5
BATCHES = 64


@contextmanager
def methods(key):
    from benchmarks.models import rev2_torch_fast as ops, rev2_torch_relative as offsets
    op, bank = key.split("+")
    with ops.implementation(op), offsets.implementation(bank):
        yield


def make_step(root, data, order, size, name):
    import torch
    from safetensors.torch import load_file
    from benchmarks.models.rev2_torch import Echo
    from benchmarks.training.rev2_torch_steps import capture
    from benchmarks.training.rev2_torch_optimizer import Optimizer

    with methods(name):
        initial = load_file(str(root / f"init-{size}.safetensors"), device="cuda:0")
        model = Echo(size=size, precision="bf16").cuda().train()
        opt = Optimizer(model, 977, warmup=256)

        def reset():
            model.load_state_dict(initial, strict=True)
            model.zero_grad(set_to_none=True)
            opt.reset()

        reset()
        replay, stats = capture(model, opt, data, order, 512, reset)

    # All CUDA graph input addresses must remain live between independent replays.
    return (replay, model, opt), stats


def estimates(times):
    if REFERENCE not in times or any(len(v) != REPEATS or not np.isfinite(v).all() or min(v) <= 0
                                     for v in times.values()):
        raise ValueError("Require all five timings per configuration")
    result = {}
    for key, rows in times.items():
        pair = np.divide(rows, times[REFERENCE])
        result[key] = dict(median_ratio=float(np.median(pair)), wins=int(np.sum(pair < 1)),
                           median_rows_s=float(512 * BATCHES / np.median(rows)))
    good = [k for k, v in result.items() if v["median_ratio"] <= .95 and v["wins"] >= 4]
    return result, min(good, key=lambda k: result[k]["median_ratio"], default=None)


def screen(root, data, seed, size, check, relative_ok):
    import torch
    rng = np.random.default_rng(seed)
    order = torch.from_numpy(rng.permutation(len(data[0]))).cuda()
    settings = [f"{a}+{b}" for b in ("baseline", "relative", "expanded") for a in ("reference", "native", "sdpa")]
    active, info, failures = {}, {}, {}
    for key in settings:
        check()
        if key.endswith("+relative") and not relative_ok:
            failures[key] = "Skipped after a failed GPU adjoint check"
            continue
        try:
            captured, stats = make_step(root, data, order, size, key)
            if key != REFERENCE:
                diff = float(np.abs(np.subtract(stats["initial_losses"], info[REFERENCE]["initial_losses"])).max())
                if not 0 <= diff <= .01:
                    raise ValueError("Warmup diverged")
                stats["initial_change"] = diff
            active[key] = captured
            info[key] = stats
        except Exception as error:
            if key == REFERENCE:
                raise
            failures[key] = f"{type(error).__name__}: {str(error)[:420]}"
        print("Prepared", size, key, failures.get(key, "ok"), flush=True)
    spans = {k: [] for k in active}
    events = torch.empty((BATCHES, 2), device="cuda")
    for i in range(REPEATS):
        ids = order[i * BATCHES * 512:(i + 1) * BATCHES * 512].split(512)
        for key in rng.permutation(list(active)).tolist():
            check()
            fn, _, opt = active[key]
            torch.cuda.synchronize()
            start = time.monotonic()
            for j, batch in enumerate(ids):
                events[j].copy_(fn(batch))
            torch.cuda.synchronize()
            spans[key].append(time.monotonic() - start)
            if opt.step_number.item() != (i + 1) * BATCHES or not torch.isfinite(events).all().item():
                raise ValueError("Missing or invalid training steps")
    rates, winner = estimates(spans)
    print(size, "warm timings", rates, winner, flush=True)
    return dict(winner=winner, measured=rates, seconds=spans, captures=info, failures=failures)


def child(root):
    import torch
    from benchmarks.models.rev2_torch_relative import check_relative
    from benchmarks.training.rev2_torch_steps import as_tensors, train

    job = json.loads((root / "config.json").read_text())

    def guard():
        if not 0 < job["until"] - time.time() <= 600:
            raise TimeoutError("Closed tuning window")

    def dataset(role):
        with np.load(root / f"{role}-input.npz", allow_pickle=False) as src:
            return as_tensors([src[f"arr_{j}"] for j in range(6)], "cuda")

    if (torch.cuda.device_count() != 1 or job["gpu"] != "B200" or "B200" not in torch.cuda.get_device_name()
            or torch.__version__.split("+")[0] != "2.9.1"):
        raise RuntimeError("Wrong device or framework")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    data, dev = dataset("train"), dataset("dev")
    result = dict(torch=torch.__version__, cuda=torch.version.cuda, screens={}, fits={})
    try:
        result["relative_ok"] = check_relative(device="cuda")
    except Exception as error:
        result.update(relative_ok=False, relative_error=f"{type(error).__name__}: {str(error)[:420]}")
    print("Exact relative-table test", result["relative_ok"], result.get("relative_error", ""), flush=True)
    for size in job["sizes"]:
        guard()
        if time.time() + 130 > job["until"]:
            break
        report = result["screens"][size] = screen(root, data, job["seed"], size, guard, result["relative_ok"])
        winner = report["winner"]
        if not winner or time.time() + 85 > job["until"]:
            continue
        fits = result["fits"][size] = {}
        for name in ([winner, REFERENCE] if job["repeat"] else [REFERENCE, winner]):
            guard()
            folder = root / name
            folder.mkdir(exist_ok=True)
            if not (folder / "dev.npz").exists():
                (folder / "dev.npz").hardlink_to(root / "dev.npz")
            init = f"init-{size}.safetensors"
            (folder / init).hardlink_to(root / init)
            torch.cuda.empty_cache()
            with methods(name):
                start = time.monotonic()
                r = train(folder, size, job["seed"], data, dev, guard)
                r.update(elapsed_s=time.monotonic() - start)
            fits[name] = r
            print(size, name, "500K updates", r["update_s"], flush=True)
    (root / "timings.json").write_text(json.dumps(result, allow_nan=False))


def compare_pair(row, group):
    choice = row["winner"]
    rates, winner = estimates(row["seconds"])
    if not winner or choice != winner or rates != row["measured"] or set(group) != {choice, REFERENCE}:
        raise ValueError("Changed screen decision or incomplete repeat")
    a, b = group[REFERENCE], group[choice]
    if (any(a[k] != b[k] for k in ("size", "params", "seed", "init", "steps", "positions", "tail", "batch"))
            or (a["steps"], a["positions"], a["batch"], a["tail"]) != (977, 500_000, 512, 288)
            or not all(0 < r["update_s"] <= r["elapsed_s"] <= 600 for r in group.values())):
        raise ValueError("Inconsistent complete training run")
    speedup = a["update_s"] / b["update_s"]
    change = b["dev"]["ce"] - a["dev"]["ce"]
    hits = (b["dev"]["hits"] - a["dev"]["hits"]) / 8192
    portable = all(r["fp32"]["changed"] <= 8 and r["fp32"]["decisions"] == 8192
                   and max(r["fp32"]["mean_logit"], r["fp32"]["mean_value"]) <= .002
                   and max(r["fp32"]["max_logit"], r["fp32"]["max_value"]) <= .03 for r in group.values())
    return dict(method=choice, speedup=speedup, ce_delta=change, hit_delta=hits,
                passed=portable and change <= .01 and hits >= -.01 and speedup >= 1.05)


def trial(job, inventory, until):
    from benchmarks.evaluation.rev2_matches import read, save
    from benchmarks.training import rev2_worker as worker
    from benchmarks.training.rev2_cuda_probe import stage
    from benchmarks.training.rev2_torch_probe import portability, prepare

    worker.guard(until)
    start = time.monotonic()
    gpu = worker.gpu_device(job["gpu"])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source, teacher, key = stage(inventory, root)
        if teacher != job["teacher"]:
            raise ValueError("Different labels")
        data, dev = prepare(root, job, key, source)
        del data
        save(root / "config.json", dict(job, until=until))
        env = dict(os.environ, PYTHONPATH="/opt/gep-torch:" + str(Path(__file__).resolve().parents[2]))
        subprocess.run([sys.executable, "-B", "-u", "-m", "benchmarks.training.rev2_torch_tune", str(root)],
                       cwd=root, env=env, check=True, timeout=max(.1, until - time.time() - 25))
        info = read(root / "timings.json")
        decisions = {}
        for size, records in info["fits"].items():
            for method, row in records.items():
                worker.guard(until)
                row.update(portability(root / method, size, dev))
            decisions[size] = compare_pair(info["screens"][size], records)
        worker.guard(until)
        return dict(info, job=job, device=gpu, decisions=decisions, elapsed_s=time.monotonic() - start)


if __name__ == "__main__":
    child(Path(sys.argv[1]))
