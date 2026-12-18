"""Fit an explicit matrix on a calibrated GPU. No games or automatic follow-up.

Use --jobs with a JSON object mapping output names to recipes. For example

    {"echo-6301": {"size":"blunder", "variant":"echo", "positions":5000000,
                   "teacher":"bt4", "blend":0.8, "seed":6301,
                   "snapshots":[1000000,3000000]}}

Only --execute uploads files or starts work. Seconds and USD apply to this
directory, including retries. Prior pilot and labeling costs are separate.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import re
import tempfile
import time

import numpy as np

from benchmarks.data import rev2_labels as labels
from benchmarks.data.rev2_bundle import prepare
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.rev2_teacher_audit import validate
from benchmarks.models.rev2 import SPRINT
from benchmarks.reporting.rev2_comparison import check_match, load
from benchmarks.reporting.rev2_hybrid import estimate
from benchmarks.reporting.rev2_sprint import GPUS, HOST, SPRINT_S
from benchmarks.training.rev2 import load_model, teacher_share
from benchmarks.training.rev2_accel import MODES
from benchmarks.training.rev2_modal import SDK, ROOT, check_stop, controlled, make_app, sources
from benchmarks.training.rev2_regret import ARMS
from benchmarks.training.rev2_tournament import save_fit
from benchmarks.training.rev2_worker import artifacts


TAIL = 5  # scaledown_window in make_app


def limit(gpu, workers, seconds, budget, *, dual=False):
    if (gpu not in GPUS or type(workers) is not int or not 1 <= workers <= 10
            or type(seconds) is not int or not 1 <= seconds <= 10_800 or not 0 < budget <= 40):
        raise ValueError("Invalid GPU, worker count, duration or USD allowance")
    host = HOST + (2 * .0000131 if dual else 0)
    ceiling = workers * (GPUS[gpu] + host) * (seconds + TAIL)
    if ceiling > budget:
        raise ValueError(f"Requested GPU window exceeds budget ({ceiling:.4f} USD)")
    return ceiling


def dual_calibration(folders, pilot, gpu, mode, jobs, source, temp):
    """Recompute speed and quality on two pairs of fresh seeds, with opposite timing order."""
    from benchmarks.training.rev2_cuda_share import comparison
    from benchmarks.training.rev2_dual import pair_jobs
    pair_jobs(jobs)
    stamp = sources(ROOT, temp / "share", cuda_share=True)
    sizes = {j["size"] for j in jobs.values()}
    if len(folders) != 2:
        raise ValueError("Both sharing trials are required")
    hashes = []
    first = read(folders[0] / "request.json")
    for i, folder in enumerate(folders):
        request = read(folder / "request.json")
        report = read(folder / "result.json")
        seeds = [6395, 6396] if i else [6393, 6394]
        job = dict(first["job"], gpu=gpu, mode=mode, seeds=seeds, repeat=bool(i), cores=4)
        if (request != dict(first, job=job) or request["source"] != source
                or request["pilot"] != digest(pilot / "result.json") or request["share_source"] != stamp
                or report["job"] != job or not 0 < report["elapsed_s"] <= 600
                or gpu.split("-")[0].rstrip("!") not in report["device"]
                or [v["seed"] for v in report["workers"]] != seeds
                or any(w["device"] != report["device"] or w["mlx"] != "0.32.5" for w in report["workers"])):
            raise ValueError("Different calibration, device, source or seed")
        for size in sizes:
            group = report["groups"][size]
            result = comparison(group)
            if (result != report["results"][size] or not result["passed"]
                    or [f["seed"] for f in group["solo"]["fits"]] != seeds
                    or any(f["size"] != size for f in group["solo"]["fits"])):
                raise ValueError(f"{size} did not pass both shared measurements")
        hashes.append(digest(folder / "result.json"))
    code = temp / "dual"
    signature = sources(ROOT, code, dual=True)
    if not (code / "benchmarks/training/rev2_dual.py").is_file():
        raise ValueError("Missing paired worker")
    return code, dict(source=signature, trials=hashes, probe=stamp, cores=4, processes=2)


def calibrated(pilot, source, gpu):
    info = read(pilot / "result.json")
    if (info["stage"] != "hybrid-pilot" or info["source"] != source or info["changed_games"] != 0
            or gpu not in info["reports"]):
        raise ValueError("Need a matching successful hybrid pilot")
    report = info["reports"][gpu]
    result = estimate(gpu, report, info["budget"])
    export = info["inventory"]["bt4.onnx"]["sha256"]
    if (result["mode"] not in MODES or report != read(pilot / (gpu.rstrip("!") + ".json"))
            or report["metrics"]["teacher"]["teacher_export"] != export
            or info["proposal"]["estimates"][gpu] != result):
        raise ValueError("Calibration report changed")
    return result["mode"], export


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate matrix key")
    return obj


def matrix(path, gpu, mode):
    jobs = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(jobs, dict) or not jobs or len({k.casefold() for k in jobs}) != len(jobs):
        raise ValueError("Expected a nonempty map of unique job names")
    required = {"size", "variant", "positions", "seed", "teacher", "blend"}
    defaults = dict(method="raw", auxiliary="none", snapshots=[])
    for name, row in jobs.items():
        if (not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", name) or not isinstance(row, dict)
                or not required <= row.keys() <= required | defaults.keys()):
            raise ValueError(f"Invalid job name or fields for {name}")
        job = {**defaults, **row, "gpu": gpu, "mode": mode, "stage": "fleet"}
        n, seed, blend, marks = (job[k] for k in ("positions", "seed", "blend", "snapshots"))
        if (job["size"] not in ("blunder", "book") or job["variant"] not in SPRINT
                or type(n) is not int or n not in (5_000_000, 10_000_000)
                or type(seed) is not int or not 0 <= seed < 2**32
                or type(blend) not in (int, float) or not 0 <= blend <= 1
                or job["teacher"] not in ("l1", "bt4", "archive")
                or (job["teacher"] == "archive") != (blend == 0)
                or job["method"] not in ("raw", "fade") or (not blend and job["method"] != "raw")
                or job["auxiliary"] not in ARMS or not isinstance(marks, list)
                or any(type(m) is not int or not 0 < m < n or m % 500_000 for m in marks)
                or marks != sorted(set(marks))):
            raise ValueError(f"Invalid recipe or snapshots for {name}")
        jobs[name] = job
    return jobs


def inputs(work, jobs, label_manifest, export):
    """Send only fit inputs, even when the standard bundle includes game material."""
    count = max(j["positions"] for j in jobs.values()) // 500_000
    bt4 = [j for j in jobs.values() if j["teacher"] == "bt4"]
    if bool(bt4) != (label_manifest is not None):
        raise ValueError("Supply --label-manifest exactly when using BT4")
    files, checks = prepare(work, count)
    manifest = read(files["manifest.json"])
    names = ["manifest.json", "dev.npz", "reference.safetensors", "reference.npz"]
    names.extend(s["file"] + ".gz" for s in manifest["shards"])
    if bt4:
        validate(work / "v63")
        entries = manifest["shards"][:max(j["positions"] for j in bt4) // 500_000]
        identity, keys = labels.bind(label_manifest, entries)
        if identity["teacher_export"] != export:
            raise ValueError("Wrong calibrated teacher")
        for entry, key in zip(entries, keys, strict=True):
            with np.load(work / "v61/data" / entry["file"], allow_pickle=False) as data:
                legal = np.arange(80) < data["count"][:, None]
            labels.unpack(key, legal)
        for job in bt4:
            job.update(identity)
        sidecars = {path.name: (path, stamp) for path, stamp, *_ in keys}
        sidecars["bt4.json"] = label_manifest, identity["labels_sha256"]
        for name, (path, sha) in sidecars.items():
            names.append(name)
            files[name] = path
            checks[name] = dict(sha256=sha, bytes=path.stat().st_size)
    return {k: files[k] for k in names}, {k: checks[k] for k in names}, manifest


def accept(folder, job, manifest, references, reply=None):
    """Apply identical validation to new and resumed returns before atomic publication."""
    previous = folder.exists()
    if previous:
        if reply is not None or folder.is_symlink():
            raise ValueError("Refusing to overwrite an existing fit")
        files, snapshots = artifacts(folder, job["snapshots"])
        reply = dict(**read(folder / "cost.json"), files=files, snapshots=snapshots)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        pending = Path(tmp) / "model"
        row = save_fit(pending, reply, job, manifest)
        key = job["size"], job["positions"], job["seed"]
        check_match(row, references.get(key, row))
        if job["method"] == "fade":
            for i, point in enumerate(row["curve"]):
                share = teacher_share(job["blend"], "fade", i * 500_000, 500_000, job["positions"])
                if not math.isclose(point["teacher_share"], share):
                    raise ValueError("Different teacher schedule")
        if (reply["mlx"] != row["mlx"] or job["gpu"].split("-")[0].rstrip("!") not in reply["device"]
                or any(reply["metrics"][k] != row[k] for k in ("size", "positions", "params", "steps", "dev"))
                or not 0 < reply["elapsed_s"] <= SPRINT_S):
            raise ValueError("Inconsistent worker measurements")
        load(pending)
        for path in [pending, *(pending / f"at-{m}" for m in job["snapshots"])]:
            load_model(path / "model.safetensors")
        seal = {k: digest(pending / k) for k in ("model.json", "cost.json")}
        if previous:
            if read(folder / "receipt.json") != seal:
                raise ValueError("Changed fit receipt")
        else:
            save(pending / "receipt.json", seal)
            pending.rename(folder)
        references.setdefault(key, row)
    return seal["model.json"]


def available(out, seconds):
    """A lost client forfeits its reservation. Include idle scale-down on every retry."""
    records = sorted(out.glob("attempt-*.json"))
    remaining = seconds
    for path in records:
        done = path.with_suffix(".done")
        if not done.exists():
            raise TimeoutError("Previous reservation has no completion receipt")
        elapsed = read(done)["elapsed"]
        if not 0 <= elapsed <= seconds:
            raise TimeoutError("Invalid or exhausted fleet receipt")
        remaining -= elapsed + TAIL
    if not 0 < remaining <= seconds:
        raise TimeoutError("Fleet window exhausted")
    return remaining, out / f"attempt-{len(records):04d}.json"


@contextmanager
def reservation(out, seconds):
    remaining, path = available(out, seconds)
    start = time.monotonic()
    until = time.time() + remaining
    save(path, dict(until=until, seconds=remaining))
    try:
        yield until
    finally:
        save(path.with_suffix(".done"), dict(elapsed=time.monotonic() - start))


def dispatch(function, missing, inventory, workers, until, stops, models, publish):
    """Only queue a replacement after verifying completed work. Stop all live calls on error."""
    with tempfile.TemporaryDirectory(dir=models) as tmp, ThreadPoolExecutor(workers) as pool:
        abort = Path(tmp) / "STOP"
        invoke = controlled(function, [*stops, abort])

        def fit(job, deadline):
            try:
                return invoke(job, inventory, deadline)
            except BaseException:
                # A sibling may still be publishing a large set of checkpoints.
                abort.touch()
                raise

        todo = iter(missing.items())
        active = {}
        try:
            while True:
                while len(active) < workers and not abort.exists():
                    item = next(todo, None)
                    if item is None:
                        break
                    name, job = item
                    # No input, including a preempted retry, may outlive the group UTC deadline.
                    deadline = min(until, time.time() + SPRINT_S)
                    active[pool.submit(fit, job, deadline)] = name
                if not active:
                    return
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    publish(active.pop(future), future.result())
        except BaseException:
            abort.touch()
            for future in active:
                future.cancel()
            raise


def run(work, out, request, files, manifest, code, modal):
    stops = [work / "v62/control/STOP", work / "v63/control/STOP", out / "STOP"]
    check_stop(stops)
    jobs, gpu, workers = request["jobs"], request["gpu"], request["workers"]
    limit(gpu, workers, request["seconds"], request["budget"], dual="dual" in request)
    models = out / "models"
    if models.is_symlink():
        raise ValueError("Refusing linked output directory")
    models.mkdir(parents=True, exist_ok=True)
    references, completed = {}, {}

    def publish(name, reply=None):
        completed[name] = accept(models / name, jobs[name], manifest, references, reply)
        print(name, "verified", completed[name], flush=True)

    with (out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(out / "request.json", request)
        for name in jobs:
            if (models / name).exists():
                publish(name)
        missing = {k: v for k, v in jobs.items() if k not in completed}
        if missing:
            check_stop(stops)
            available(out, request["seconds"])
            with modal.enable_output(), modal.Volume.ephemeral() as volume:
                with volume.batch_upload() as batch:
                    for name, path in files.items():
                        check_stop(stops)
                        batch.put_file(path, "/" + name)
                check_stop(stops)
                options = dict(cuda_repeat=True) if request.get("kernel") else {}
                if "dual" in request:
                    options["dual"] = True
                app, functions, _ = make_app(modal, code, volume, dict(gpu=gpu, workers=workers), **options)
                with app.run(), reservation(out, request["seconds"]) as until:
                    args = (missing, request["inventory"], workers, until, stops, models, publish)
                    if "dual" in request:
                        from benchmarks.training.rev2_dual import dispatch_pairs
                        dispatch_pairs(dispatch, functions[gpu], jobs, *args)
                    else:
                        dispatch(functions[gpu], *args)
        save(out / "result.json", dict(models=completed, request=digest(out / "request.json")))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "pilot", "jobs", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--label-manifest", type=Path)
    optim = p.add_mutually_exclusive_group()
    optim.add_argument("--kernels", type=Path, nargs=2, metavar=("SCREEN", "REPEAT"),
                       help="Use a twice-verified implementation on the measured GPU")
    optim.add_argument("--dual", type=Path, nargs=2, metavar=("FIRST", "REPEAT"),
                       help="Train adjacent matched seeds concurrently on a verified GPU")
    p.add_argument("--gpu", choices=tuple(GPUS), required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--budget", type=float, required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    usd = limit(args.gpu, args.workers, args.seconds, args.budget, dual=bool(args.dual))
    work, out = args.work.resolve(), args.out.resolve()
    if not out.is_relative_to(work / "v63") or out == work / "v63":
        p.error("Keep each fleet under WORK/v63")
    with tempfile.TemporaryDirectory(dir=work / "v63") as tmp:
        code = Path(tmp) / "standard"
        source = sources(ROOT, code)
        mode, export = calibrated(args.pilot, source, args.gpu)
        jobs = matrix(args.jobs, args.gpu, mode)
        kernel = {}
        if args.kernels:
            from benchmarks.training.rev2_kernel_gate import validated
            code, kernel = validated(args.kernels, args.pilot, args.gpu, mode, jobs, source, Path(tmp))
            for job in jobs.values():
                job.update(implementation=kernel["implementation"])
            print("Verified CUDA implementation", kernel, flush=True)
        files, checks, manifest = inputs(work, jobs, args.label_manifest, export)
        request = dict(source=source, pilot=digest(args.pilot / "result.json"), inventory=checks,
                       jobs=jobs, gpu=args.gpu, workers=args.workers, seconds=args.seconds,
                       budget=args.budget, planned_usd=usd)
        if kernel:
            request["kernel"] = kernel
        if args.dual:
            code, request["dual"] = dual_calibration(args.dual, args.pilot, args.gpu, mode, jobs, source, Path(tmp))
            print("Verified two-process configuration", request["dual"], flush=True)
        print(len(jobs), "fits", args.gpu, args.workers, mode, args.seconds, "seconds",
              f"{usd:.4f} USD including scale-down", flush=True)
        if not args.execute:
            print("Offline only. No uploads or jobs.")
            return
        import modal
        if modal.__version__ != SDK:
            p.error(f"Expected modal=={SDK}")
        run(work, out, request, files, manifest, code, modal)


if __name__ == "__main__":
    main()
