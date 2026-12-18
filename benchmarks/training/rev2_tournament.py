"""Run the two development rounds. CPU games can start as soon as both players exist."""
from concurrent.futures import as_completed, ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

from benchmarks.evaluation.rev2_matches import L1, digest, read, save, summarize
from benchmarks.data.rev2_bt4 import EXPORTS
from benchmarks.models.rev2 import build, SPRINT
from benchmarks.reporting.rev2_sprint import LANES, matrix, rank
from benchmarks.training.rev2_accel import MODES
from benchmarks.training.rev2_regret import ARMS, WEIGHT
from benchmarks.training.rev2_worker import guard
from gep.models.backbone import count_params


def persist(folder, files, expected):
    if set(files) != set(expected):
        raise ValueError("Incomplete or unexpected files from worker")
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        if Path(name).name != name:
            raise ValueError("Unexpected file name")
        (folder / name).write_bytes(data)


@lru_cache(maxsize=12)
def expected_params(size, variant):
    if size not in ("blunder", "book") or variant not in SPRINT:
        raise ValueError("Unexpected player")
    params = count_params(build(size, variant))
    if params > {"blunder": 471028, "book": 999999}[size]:
        raise ValueError("Exceeded inference parameter budget")
    return params


def verify_snapshots(snapshots, marks, record):
    if set(snapshots) != set(map(str, marks)) or record.get("snapshots", []) != marks:
        raise ValueError("Missing or unexpected snapshots")
    for mark in marks:
        files = snapshots[str(mark)]
        if set(files) != {"model.json", "model.safetensors"} or not 0 < mark < record["positions"] or mark % 500_000:
            raise ValueError("Wrong snapshot files or boundaries")
        index = mark // 500_000
        row = record["curve"][index - 1]
        note = json.loads(files["model.json"])
        expected = {k: v for k, v in record.items() if k not in
                    ("curve", "train_s", "last_session_s", "predictions_sha256")}
        expected.update(schedule_positions=record["positions"], schedule_steps=record["steps"],
                        positions=mark, steps=index * 977, shards=record["shards"][:index],
                        dev=row["dev"], weights_sha256=hashlib.sha256(files["model.safetensors"]).hexdigest())
        if (row["positions"] != mark or row["step"] != expected["steps"] or note != expected
                or hashlib.sha256(files["model.json"]).hexdigest() != row["snapshot_sha256"]):
            raise ValueError("Invalid snapshot content")


def save_fit(folder, result, job, manifest):
    if result["job"] != job:
        raise ValueError("Wrong job returned")
    files = result["files"]
    record = json.loads(files["model.json"])
    count = {1_000_000: 2, 5_000_000: 10, 10_000_000: 20}[job["positions"]]
    shards = manifest["shards"][:count]
    size = job.get("size", "blunder")
    aux = job.get("auxiliary", "none")
    teacher = job.get("teacher_export")
    labels = job.get("labels_sha256")
    params = expected_params(size, job["variant"])
    if (len(shards) != count or aux not in ARMS or (labels is None) != (teacher is None)
            or teacher is not None and (teacher not in EXPORTS or not job["blend"])):
        raise ValueError("Invalid experiment inputs")
    expected = dict(inference="rev2", size=size, positions=job["positions"], params=params,
                    labels_sha256=labels, teacher_export=teacher,
                    auxiliary_weight=None if aux == "none" else WEIGHT,
                    training_params=None if aux == "none" else params + 33,
                    batch=512, warmup=256, variant=job["variant"], seed=job["seed"],
                    blend=job["blend"], precision="bf16", optimizer="muon", passes=2,
                    steps=len(shards) * 977, shards=shards, dev_sha256=manifest["dev"])
    if (record.get("batching", MODES["ordinary"]) != MODES[job["mode"]]
            or any(record.get(k) != v for k, v in expected.items())
            or record.get("order_seed", job["seed"]) != job["seed"]
            or record.get("teacher_adjustment", "raw") != job.get("method", "raw")
            or record.get("auxiliary", "none") != aux
            or record["weights_sha256"] != result["metrics"]["weights"]):
        raise ValueError("Different training recipe or input data")
    for name, k in (("model.safetensors", "weights_sha256"), ("predictions.npz", "predictions_sha256")):
        if hashlib.sha256(files[name]).hexdigest() != record[k]:
            raise ValueError("Damaged model artifact")
    snapshots = result.get("snapshots", {})
    verify_snapshots(snapshots, sorted(job.get("snapshots", ())), record)
    persist(folder, files, ("model.json", "model.safetensors", "predictions.npz"))
    for mark, pair in snapshots.items():
        persist(folder / f"at-{mark}", pair, ("model.json", "model.safetensors"))
    save(folder / "cost.json", {k: v for k, v in result.items() if k not in ("files", "snapshots")})
    return record


def save_games(folder, result, book_sha, a, b, count=128):
    """Check the actual players and recompute the score from the returned game records."""
    summary = result["summary"]
    names = [f"block-{i:06}.json" for i in range(0, count, 32)]
    persist(folder, result["files"], [*names, "summary.json", "manifest.json"])
    manifest = read(folder / "manifest.json")
    stamp = digest(folder / "manifest.json")
    if (summary != read(folder / "summary.json") or summary["manifest_sha256"] != stamp
            or any(summary[k] != v for k, v in manifest.items())
            or manifest["openings_sha256"] != book_sha or manifest["cap"] != 320
            or manifest["candidate"]["weights_sha256"] != a or manifest["opponent"]["weights_sha256"] != b):
        raise ValueError("Changed game inputs or outputs")
    rows = []
    for name in names:
        block = read(folder / name)
        if (block["manifest_sha256"] != stamp or digest(folder / name) != summary["blocks_sha256"][name]):
            raise ValueError("Changed game records")
        rows.extend(block["games"])
    if len(rows) != count * 2 or any(
            row["opening"] != i // 2 or row["candidate_white"] is not (i % 2 == 0)
            for i, row in enumerate(rows)):
        raise ValueError("Missing paired game")
    recomputed = summarize([rows])
    if any(recomputed[k] != summary[k] for k in ("wins", "draws", "losses", "incomplete", "observed_score_bounds")):
        raise ValueError("Score disagrees with games")
    save(folder / "timing.json", dict(elapsed_s=result["elapsed_s"]))
    return rows


def run_stage(out, stage, challenger, fleet, manifest, inventory, until, fit, play):
    from benchmarks.reporting.rev2_comparison import check_match
    jobs, games = matrix(stage, challenger)
    ready, records, scores, pending = {}, {}, {}, set(games)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "matrix.json", dict(jobs=jobs, matches=games, fleet=fleet))

    def train(job):
        guard(until)
        return fit(job, inventory, until)

    def match(a, b):
        guard(until)
        return play(stage, a, b, inventory, until)

    with ThreadPoolExecutor(fleet["workers"]) as gpu, ThreadPoolExecutor(LANES) as cpu:
        tasks, grading = {}, {}
        for key, basic in jobs.items():
            job = dict(**basic, mode=fleet["mode"], gpu=fleet["gpu"])
            tasks[gpu.submit(train, job)] = key, job
        try:
            for task in as_completed(tasks):
                key, job = tasks[task]
                result = task.result()
                record = save_fit(out / "models" / key, result, job, manifest)
                for other in records.values():
                    if other["seed"] == record["seed"]:
                        check_match(record, other)
                records[key] = record
                ready[key] = {n: result["files"][n] for n in ("model.json", "model.safetensors")}
                print(stage, key, round(result["metrics"]["fit_s"], 1), "s", flush=True)
                for a, b in games:
                    if (a, b) in pending and a in ready and (b in ready or b == "l1"):
                        grading[cpu.submit(match, ready[a], ready.get(b))] = a, b
                        pending.remove((a, b))
            for task in as_completed(grading):
                a, b = grading[task]
                result = task.result()
                rival = L1 if b == "l1" else records[b]["weights_sha256"]
                save_games(out / "games" / f"{a}-vs-{b}", result, inventory[stage + ".json"]["sha256"],
                           records[a]["weights_sha256"], rival)
                scores[a, b] = result["summary"]["observed_score_bounds"]
        finally:
            for task in (*tasks, *grading):
                task.cancel()
    report = rank(jobs, games, scores)
    save(out / "ranking.json", report)
    return report


def tournament(out, fleet, manifest, inventory, until, fit, play):
    first = run_stage(out / "screen", "screen", None, fleet, manifest, inventory, until, fit, play)
    if first["advance"] is None:
        return dict(stop="No eligible design")
    if time.time() + fleet["final_s"] > until:
        return dict(stop="Insufficient time for both final seeds", shortlist=first["advance"])
    second = run_stage(out / "final", "final", first["advance"], fleet, manifest, inventory, until, fit, play)
    return dict(stop="Development complete", shortlist=first["advance"], replicated=second["advance"])
