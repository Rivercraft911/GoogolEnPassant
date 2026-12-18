"""Replay the 5M Echo seed pair on one B200 after two successful graph checks."""

import argparse
from pathlib import Path
import tempfile
import time

import numpy as np

from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_comparison import check_match, load
from benchmarks.reporting.rev2_sprint import PILOT_S
from benchmarks.training.rev2 import load_model
from benchmarks.training.rev2_fleet import calibrated, inputs, limit
from benchmarks.training.rev2_modal import ROOT, SDK, check_stop, controlled, make_app, sources
from benchmarks.training.rev2_torch_probe import compare
from benchmarks.training.rev2_torch_tune import REFERENCE, compare_pair


SIZE = "blunder"
SEEDS = [6351, 6352]


def qualify(root, source, graph_source, tune_source):
    """Require two graph wins. Use the operator change only if the same method also won twice."""
    methods, receipts = [], {}
    for name, stamp, offset in [("graph", graph_source, 6397), ("tuned", tune_source, 6401)]:
        for i, suffix in enumerate(("", "-repeat")):
            key = name + "-b200" + suffix
            folder = root / key
            query, record = (read(folder / f) for f in ("request.json", "result.json"))
            receipts[key] = {f: digest(folder / f) for f in ("request.json", "result.json")}
            job = record["job"]
            if (query["source"] != source or query["graph_source"] != stamp or query["job"] != job
                    or job["gpu"] != "B200" or job["seed"] != offset + i or job["repeat"] != bool(i)):
                raise ValueError("Inconsistent graph calibration")
            if name == "graph":
                decision = compare(record["controls"][SIZE], record["graph"]["fits"][SIZE])
                if not decision["candidate"] or decision != record["comparisons"][SIZE]:
                    raise ValueError("Unqualified graph replay")
            elif SIZE in record["fits"]:
                decision = compare_pair(record["screens"][SIZE], record["fits"][SIZE])
                if decision != record["decisions"][SIZE]:
                    raise ValueError("Operator decision changed")
                if decision["passed"]:
                    methods.append(decision["method"])
    return (methods[0] if len(methods) == 2 and methods[0] == methods[1] else REFERENCE), receipts


def references(sweep, inventory):
    request = read(sweep / "request.json")
    if request["inventory"] != inventory or "dual" not in request:
        raise ValueError("Different development data or execution mode")
    refs, times, stamps = {}, [], {}
    for seed in SEEDS:
        p = sweep / "models" / f"echo-{seed}"
        stamps[str(seed)] = seal = read(p / "receipt.json")
        if seal != {k: digest(p / k) for k in ("model.json", "cost.json")}:
            raise ValueError("Changed Echo baseline")
        load(p)
        meta, cost = read(p / "model.json"), read(p / "cost.json")
        if (cost["shared_seeds"] != SEEDS or cost["job"]["teacher"] != "l1" or meta["seed"] != seed
                or meta["size"] != SIZE or meta["variant"] != "echo" or meta["blend"] != .8
                or meta["steps"] != 9770 or meta["positions"] != 5_000_000 or cost["job"]["gpu"] != "B200"
                or meta.get("auxiliary") or meta.get("teacher_adjustment") or meta.get("teacher_export")):
            raise ValueError("Wrong comparison recipe")
        refs[str(seed)] = meta
        times.append(cost["elapsed_s"])
    if times[0] != times[1] or not 0 < times[0] <= 3000:
        raise ValueError("Expected the same device window")
    return refs, times[0], stamps


def assess(job, baselines, baseline_s, result):
    """Keep update rates and the actual seconds paid for two models separate."""
    if (result["job"] != job or "B200" not in result["device"] or result["torch"].split("+")[0] != "2.9.1"
            or set(result["fits"]) != set(baselines) or set(baselines) != set(map(str, SEEDS))
            or not 0 < result["setup_s"] < result["elapsed_s"] <= PILOT_S):
        raise ValueError("Wrong graph response")
    players, scores = {}, {}
    durations = result["setup_s"]
    for key, ref in baselines.items():
        r = result["fits"][key]
        if (r["method"] != job["method"] or r["params"] != ref["params"] or str(r["seed"]) != key
                or not r["finite"] or (r["batch"], r["tail"], r["warmup"]) != (512, 288, 256)
                or not 0 < r["update_s"] <= r["elapsed_s"]
                or not np.isclose(sum(x["train_s"] for x in r["curve"]), r["update_s"])
                or any(not 0 < x["train_s"] or not np.isfinite(x["mean_batch_loss"]).all() for x in r["curve"])):
            raise ValueError("Different steps or timing")
        durations += r["elapsed_s"]
        data = result["inputs"]
        player = dict(inference="rev2", variant="echo", batch=512, warmup=256, optimizer="muon",
                      precision="bf16", blend=.8, passes=2, mlx=ref["mlx"], training_backend="torch-graph",
                      torch=result["torch"], implementation=r["method"], weights_sha256=r["weights"],
                      train_s=r["update_s"], init=data["initials"][key], dev_sha256=data["dev_sha256"],
                      shards=data["shards"], **{k: r[k] for k in ("size", "params", "positions", "seed",
                                                                "steps", "curve", "dev")})
        check_match(player, ref)
        players[key] = player
        export = r["fp32"]
        ce = r["dev"]["ce"] - ref["dev"]["ce"]
        hits = (r["dev"]["hits"] - ref["dev"]["hits"]) / 8192
        portable = (export["decisions"] == 8192 and 0 <= export["changed"] <= 8
                    and np.isfinite(list(export.values())).all()
                    and max(export["mean_value"], export["mean_logit"]) <= .002
                    and max(export["max_value"], export["max_logit"]) <= .03)
        scores[key] = dict(ce_delta=ce, hit_delta=hits, portable=portable,
                           passed=portable and ce <= .01 and hits >= -.01)
    if durations > result["elapsed_s"]:
        raise ValueError("Serial timings exceed total duration")
    ratio = baseline_s / result["elapsed_s"]
    return players, dict(scores=scores, dual_mlx_s=baseline_s, graph_s=result["elapsed_s"],
                         throughput=ratio, promising=ratio >= 1.1 and all(x["passed"] for x in scores.values()))


def publish(folder, players, files):
    if set(players) != set(files):
        raise ValueError("Missing trained weights")
    for key, row in players.items():
        path = folder / "models" / f"graph-{key}"
        path.mkdir(parents=True)
        weights = path / "model.safetensors"
        weights.write_bytes(files[key])
        if digest(weights) != row["weights_sha256"]:
            raise ValueError("Different weights after transfer")
        save(path / "model.json", row)
        load_model(weights)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    work = args.work.resolve()
    root = work / "v63"
    out = args.out.resolve() if args.out else root / "graph-5m"
    if not out.is_relative_to(root) or out == root:
        p.error("Use a fresh directory under WORK/v63")
    import modal
    if modal.__version__ != SDK:
        p.error(f"Expected modal=={SDK}")
    cap = limit("B200", 1, PILOT_S, 1.30)
    stops = [work / "v62/control/STOP", root / "control/STOP", out / "STOP"]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        temp = Path(tmp)
        base = sources(ROOT, temp / "base")
        _, export = calibrated(root / "pilot-fp32", base, "B200")
        graph = sources(ROOT, temp / "graph", torch_graph=True)
        tune = sources(ROOT, temp / "tune", torch_graph=True, torch_tune=True)
        method, receipts = qualify(root, base, graph, tune)
        code = temp / "code"
        stamp = sources(ROOT, code, torch_graph=True, torch_train=True)
        if not (code / "benchmarks/training/rev2_torch_train.py").is_file():
            raise ValueError("Missing committed graph trainer")
        job = dict(gpu="B200", seeds=SEEDS, size=SIZE, method=method, count=10, blend=.8)
        jobs = {"echo": dict(teacher="l1", positions=5_000_000)}
        files, inventory, _ = inputs(work, jobs, None, export)
        refs, baseline_s, seals = references(root / "fleet-sweep", inventory)
        request = dict(job=job, worker=stamp, calibration=receipts, references=seals,
                       seconds=PILOT_S, planned_usd=cap, inventory=inventory)
        options = dict(probe_gpu="B200", torch_graph=True, torch_train=True)
        print(job, stamp, cap, "USD max", flush=True)
        if not args.execute:
            make_app(modal, code, modal.Volume.from_name("gep-kernel-dry-run"), **options)
            print("Offline check only")
            return

        check_stop(stops)
        out.mkdir(parents=True, exist_ok=False)
        save(out / "request.json", request)
        with modal.enable_output(), modal.Volume.ephemeral() as volume:
            with volume.batch_upload() as batch:
                for name, path in files.items():
                    check_stop(stops)
                    batch.put_file(path, "/" + name)
            check_stop(stops)
            app, workers, _ = make_app(modal, code, volume, **options)
            with app.run():
                result = controlled(workers["B200"], stops)(job, inventory, time.time() + PILOT_S)
            blobs = result.pop("files")
            save(out / "result.json", result)
            players, scores = assess(job, refs, baseline_s, result)
            publish(out, players, blobs)
            save(out / "decision.json", scores)
            print(scores)


if __name__ == "__main__":
    main()
