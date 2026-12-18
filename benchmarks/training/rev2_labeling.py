"""Prepare a 5M BT4 cache in ten restartable shards. Default to an offline check."""

import argparse
from contextlib import contextmanager
from math import ceil
from pathlib import Path
import tempfile
import time

import numpy as np

from benchmarks.data import rev2_labels as labels
from benchmarks.data.rev2_bundle import prepare, inventory
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.rev2_teacher_audit import GATE, validate
from benchmarks.reporting.rev2_hybrid import plan
from benchmarks.reporting.rev2_sprint import GPUS, HOST, PILOT_S
from benchmarks.training.rev2_modal import SDK, ROOT, check_stop, controlled, make_app, sources


def select(pilot, source, export):
    """Recompute the 5M recommendation from a successful calibration of this code."""
    data = read(pilot / "result.json")
    if (data["stage"] != "hybrid-pilot" or data["source"] != source or data["changed_games"] != 0
            or data["inventory"]["bt4.onnx"]["sha256"] != export):
        raise ValueError("Need a matching hybrid pilot and identical CPU replay")
    choice = plan(data["reports"], data["budget"])
    gpu = choice["label_gpu"]
    if not gpu or choice != data["proposal"]:
        raise ValueError("No calibrated teacher device in budget")
    measured = data["reports"][gpu]
    if (measured["metrics"]["teacher"]["teacher_export"] != export
            or measured != read(pilot / (gpu.rstrip("!") + ".json"))):
        raise ValueError("The measured teacher or timing report changed")
    estimate = choice["estimates"][gpu]
    rate = GPUS[gpu] + HOST
    allowance = data["budget"] - estimate["pilot_and_reserve"]
    # Never give the label pass the rest of the overnight budget. Allow one
    # extra minute for returning the files, bounded by the pilot allowance.
    seconds = min(int(allowance / rate), ceil(estimate["gpu_seconds"]["first_labels"]) + 60)
    return dict(gpu=gpu, seconds=seconds, planned_usd=rate * seconds, pilot=digest(pilot / "result.json"))


def verify(root, source, entry, job, receipt):
    """Validate against the original local row count and legal support before publication."""
    item = receipt["meta"]
    i = job["index"]
    if (receipt["job"] != job or item["file"] != f"bt4-{i:02d}.npz" or item["rows"] != entry["rows"]
            or item["source_sha256"] != entry["sha256"] or item["export"] != job["export"]
            or not 0 < item["seconds"] <= receipt["elapsed_s"] <= PILOT_S):
        raise ValueError("Wrong teacher job, source rows or timing")
    with np.load(check(source, entry["sha256"]), allow_pickle=False) as data:
        legal = np.arange(80) < data["count"][:, None]
    if len(legal) != item["rows"]:
        raise ValueError("Wrong source count")
    key = (root / item["file"], item["sha256"], entry["sha256"], job["export"])
    labels.unpack(key, legal)
    return item


def accept(root, source, entry, job, result=None):
    """Rename a verified directory once. Incomplete returns never become training inputs."""
    i = job["index"]
    folder = root / f"part-{i:02d}"
    if not folder.exists():
        if result is None:
            return None
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            pending = Path(tmp) / "part"
            pending.mkdir()
            (pending / f"bt4-{i:02d}.npz").write_bytes(result["blob"])
            receipt = {k: v for k, v in result.items() if k != "blob"}
            verify(pending, source, entry, job, receipt)
            save(pending / "receipt.json", receipt)
            pending.rename(folder)
    item = verify(folder, source, entry, job, read(folder / "receipt.json"))
    path = root / item["file"]
    if not path.exists():
        path.hardlink_to(folder / item["file"])
    check(path, item["sha256"])
    return item


@contextmanager
def reservation(root, seconds):
    """Charge a lost process its entire reservation. Bound retries across invocations."""
    elapsed = 0.
    records = sorted(root.glob("attempt-*.json"))
    for path in records:
        item = read(path)
        end = path.with_suffix(".done")
        elapsed += read(end)["elapsed"] if end.exists() else item["limit"]
    limit = min(PILOT_S, seconds - elapsed)
    if limit <= 0:
        raise TimeoutError("Label time reserved for this pilot is exhausted")
    path = root / f"attempt-{len(records):04d}.json"
    save(path, dict(start=time.time(), limit=limit))
    start = time.monotonic()
    try:
        yield time.time() + limit
    finally:
        save(path.with_suffix(".done"), dict(elapsed=time.monotonic() - start))


def run(work, code, files, checks, request, modal):
    import fcntl
    root = work / "v63/labels/5m"
    stops = [root / "STOP", work / "v63/control/STOP", work / "v62/control/STOP"]
    check_stop(stops)
    root.mkdir(parents=True, exist_ok=True)
    entries = read(files["manifest.json"])["shards"]
    gpu = request["gpu"]
    jobs = [dict(index=i, gpu=gpu, export=request["export"]) for i in range(10)]
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(root / "request.json", request)
        items = []
        for job, entry in zip(jobs, entries, strict=True):
            check_stop(stops)
            items.append(accept(root, work / "v61/data" / entry["file"], entry, job))
        missing = [i for i, row in enumerate(items) if row is None]
        if missing:
            only = ["manifest.json", "bt4.onnx", *(entries[i]["file"] + ".gz" for i in missing)]
            with modal.enable_output(), modal.Volume.ephemeral() as volume:
                with volume.batch_upload() as batch:
                    for name in only:
                        check_stop(stops)
                        batch.put_file(files[name], "/" + name)
                app, workers, _ = make_app(modal, code, volume, hybrid=True, label_gpu=gpu)
                with app.run():
                    worker = controlled(workers[gpu], stops)
                    for i in missing:
                        check_stop(stops)
                        with reservation(root, request["seconds"]) as until:
                            result = worker(jobs[i], {k: checks[k] for k in only}, until)
                        source = work / "v61/data" / entries[i]["file"]
                        items[i] = accept(root, source, entries[i], jobs[i], result)
                        print("Verified shard", i, flush=True)
                        del result
        check_stop(stops)
        print(labels.publish(root / "bt4.json", request["export"], items, entries))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    if args.execute and not args.pilot:
        p.error("The paid label pass requires --pilot from a completed hybrid-pilot")
    import modal
    if modal.__version__ != SDK:
        p.error(f"Expected modal=={SDK}")
    work = args.work.resolve()
    root = work / "v63"
    validate(root)
    base, _ = prepare(work, 10)
    files = {k: v for k, v in base.items() if k == "manifest.json" or k.endswith(".npz.gz")}
    files["bt4.onnx"] = root / "bt4/bt4-f16.onnx"
    checks = inventory(files)
    export = checks["bt4.onnx"]["sha256"]
    if labels.EXPORTS.get(export) != "f16" or len(files) != 12:
        raise ValueError("Missing teacher or training data")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        code = Path(tmp)
        source = sources(ROOT, code)
        selected = select(args.pilot, source, export) if args.pilot else {}
        request = dict(source=source, gate=GATE, export=export, inventory=checks, **selected)
        if not args.execute:
            volume = modal.Volume.from_name("gep-rev2-dry-run")
            for gpu in ([selected["gpu"]] if selected else GPUS):
                make_app(modal, code, volume, hybrid=True, label_gpu=gpu)
            print("Offline only", selected or "needs calibration", len(files), "files",
                  sum(v["bytes"] for v in checks.values()), "bytes", source)
            return
        run(work, code, files, checks, request, modal)


if __name__ == "__main__":
    main()
