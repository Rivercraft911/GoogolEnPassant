"""Prepare 5M BT4 labels or extend a verified first pass with --extend-10m.

The second pass keeps its own receipts under labels/10m/second and the same
time allowance as the first. Both commands are offline unless given --execute.
"""

import argparse
from contextlib import contextmanager
from math import ceil
from pathlib import Path
import tempfile
import time

import numpy as np

from benchmarks.data import rev2_labels as labels
from benchmarks.data.rev2_bundle import prepare, inventory, pack
from benchmarks.data.rev2_cache import BLOCK, PROTECTED, check
from benchmarks.data.rev2_sprint import MANIFEST
from benchmarks.evaluation.rev2_matches import L1, digest, read, save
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


def first_pass(work, entries, request):
    """Check the first ten receipts and legal probabilities without repairing or rewriting them."""
    root = work / "v63/labels/5m"
    manifest = root / "bt4.json"
    previous = read(root / "request.json")
    if (any(previous.get(k) != v for k, v in request.items())
            or previous["inventory"]["bt4.onnx"]["sha256"] != request["export"]):
        raise ValueError("First label pass used a different pilot, teacher or allowance")
    info, _ = labels.bind(manifest, entries)
    items = read(manifest)["shards"]
    if info["teacher_export"] != request["export"] or len(items) != 10:
        raise ValueError("Expected the original 5M teacher manifest")
    for i, (entry, item) in enumerate(zip(entries, items, strict=True)):
        folder = root / f"part-{i:02d}"
        job = dict(index=i, gpu=request["gpu"], export=request["export"])
        source = work / "v61/data" / entry["file"]
        if (verify(folder, source, entry, job, read(folder / "receipt.json")) != item
                or not (root / item["file"]).samefile(folder / item["file"])):
            raise ValueError(f"First label receipt differs from published shard {i}")
    return info["labels_sha256"], items


def extension(work, staging, request):
    """Give the calibrated ten-shard worker local names for V61 shards 10 through 19."""
    data = work / "v61/data"
    original = read(check(data / "manifest20.json", MANIFEST))["shards"]
    if len(original) != 20 or len({s["sha256"] for s in original}) != 20:
        raise ValueError("Expected twenty distinct V61 shards")
    entries = []
    for i, item in enumerate(original):
        audit = dict(source=item["sha256"], protected=list(PROTECTED.values()), checker=1)
        if (item["file"] != f"shard{i:02d}.npz" or item["rows"] != BLOCK
                or item["teacher"] != L1 or read(data / f"audit{i:02d}.json") != audit):
            raise ValueError(f"Wrong V61 shard or audit {i}")
        entries.append({k: item[k] for k in ("file", "rows", "sha256")})
    stamp, first = first_pass(work, entries[:10], request)
    staging.mkdir()
    files = {"manifest.json": staging / "manifest.json"}
    aliases = []
    for i, entry in enumerate(entries[10:]):
        alias = f"shard{i:02d}.npz"
        aliases.append(dict(entry, file=alias))
        files[alias + ".gz"] = pack(data / entry["file"], staging, entry["sha256"])
    save(files["manifest.json"], dict(shards=aliases, source=MANIFEST, offset=10))
    request.update(first_sha256=stamp, offset=10)
    return files, (entries, first)


def combine(root, request, entries, first, second):
    """Preserve both original job indices in their receipts. Renumber only the final links."""
    primary = root.parent / "5m"
    check(primary / "bt4.json", request["first_sha256"])
    items = []
    for i, item in enumerate(first + second):
        source = (primary if i < 10 else root / "second") / item["file"]
        path = root / f"bt4-{i:02d}.npz"
        if not path.exists():
            path.hardlink_to(source)
        if path.is_symlink() or not path.samefile(source):
            raise ValueError("Different existing teacher link")
        items.append(dict(item, file=path.name))
    return labels.publish(root / "bt4.json", request["export"], items, entries)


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


def run(work, code, files, checks, request, modal, *, prefix=None):
    import fcntl
    if request.get("offset", 0) != (10 if prefix else 0):
        raise ValueError("Wrong labeling pass")
    base = work / "v63/labels"
    root = base / ("10m/second" if prefix else "5m")
    stops = [root / "STOP", work / "v63/control/STOP", work / "v62/control/STOP"]
    entries = read(files["manifest.json"])["shards"]
    if prefix:
        full, first = prefix
        check(base / "5m/bt4.json", request["first_sha256"])
        if entries != [dict(s, file=f"shard{i:02d}.npz") for i, s in enumerate(full[10:])]:
            raise ValueError("Worker aliases differ from original sources")
        entries = full[10:]
        stops.extend([base / "5m/STOP", base / "10m/STOP"])
    check_stop(stops)
    root.mkdir(parents=True, exist_ok=True)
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
            only = ["manifest.json", "bt4.onnx", *(f"shard{i:02d}.npz.gz" for i in missing)]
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
                        print("Verified shard", entries[i]["file"], flush=True)
                        del result
        check_stop(stops)
        print(labels.publish(root / "bt4.json", request["export"], items, entries))
        if prefix:
            print("10M", combine(root.parent, request, full, first, items))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--extend-10m", action="store_true", help="Reuse the first 5M and label only shards 10 to 19")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    if (args.execute or args.extend_10m) and not args.pilot:
        p.error("Execution and extension require --pilot from a completed hybrid-pilot")
    work = args.work.resolve()
    root = work / "v63"
    validate(root)
    teacher = root / "bt4/bt4-f16.onnx"
    export = digest(teacher)
    if labels.EXPORTS.get(export) != "f16":
        raise ValueError("Missing teacher")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        code = Path(tmp) / "code"
        source = sources(ROOT, code)
        selected = select(args.pilot, source, export) if args.pilot else {}
        request = dict(source=source, gate=GATE, export=export, **selected)
        prefix = None
        if args.extend_10m:
            files, prefix = extension(work, Path(tmp) / "inputs", request)
        else:
            base, _ = prepare(work, 10)
            files = {k: v for k, v in base.items() if k == "manifest.json" or k.endswith(".npz.gz")}
        files["bt4.onnx"] = teacher
        checks = inventory(files)
        if checks["bt4.onnx"]["sha256"] != export or len(files) != 12:
            raise ValueError("Changed teacher or missing training data")
        request["inventory"] = checks
        if not args.execute:
            print("Offline only", "second 5M" if prefix else "first 5M",
                  selected or "needs calibration", len(files), "files",
                  sum(v["bytes"] for v in checks.values()), "bytes", source)
            return
        import modal
        if modal.__version__ != SDK:
            p.error(f"Expected modal=={SDK}")
        run(work, code, files, checks, request, modal, prefix=prefix)


if __name__ == "__main__":
    main()
