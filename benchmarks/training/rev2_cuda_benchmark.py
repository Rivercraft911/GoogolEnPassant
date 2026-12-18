"""Profile one verified shard on one measured GPU. No rental without --execute."""

import argparse
from pathlib import Path
import tempfile
import time

from benchmarks.data import rev2_labels as labels
from benchmarks.data.rev2_bundle import inventory
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_sprint import GPUS, HOST, PILOT_S
from benchmarks.training.rev2_cuda_probe import ratios, shortlist
from benchmarks.training.rev2_fleet import calibrated
from benchmarks.training.rev2_labeling import verify
from benchmarks.training.rev2_modal import SDK, ROOT, check_stop, controlled, make_app, sources


def inputs(work, pilot, temp, export):
    """Use the same board, reference and teacher files as both live trials."""
    base = work / "v62/transfer"
    root = work / "v63"
    cache = root / "labels/5m"
    files = {
        "manifest.json": base / "manifest-2.json", "shard00.npz.gz": base / "shard00.npz.gz",
        "dev.npz": base / "dev.npz", "reference.npz": base / "reference.npz",
        "reference.safetensors": work / "v61/runs/select/blunder-echo-6131/model.safetensors",
        "book-reference.npz": root / "transfer/book-reference.npz",
        "book-reference.safetensors": work.parent / "releases/v1.0.0/book.safetensors",
    }
    checks = read(pilot / "result.json")["inventory"]
    if inventory(files) != {k: checks[k] for k in files}:
        raise ValueError("Reference files changed since the hybrid pilot")
    shard = read(files["manifest.json"])["shards"][0]
    request = read(cache / "request.json")
    if request["pilot"] != digest(pilot / "result.json") or request["export"] != export:
        raise ValueError("First teacher shard is not from this pilot")
    job = dict(index=0, gpu=request["gpu"], export=export)
    item = verify(cache, work / "v61/data" / shard["file"], shard, job, read(cache / "part-00/receipt.json"))
    target = temp / item["file"]
    target.hardlink_to(cache / item["file"])
    files[target.name] = target
    files["bt4.json"] = temp / "bt4.json"
    teacher = labels.publish(files["bt4.json"], export, [item], [shard])
    return files, teacher


def qualify(report):
    """A warm-step improvement by itself cannot justify changing the recipe."""
    screen = report["screen"]
    winner = screen["winner"]
    if not winner or screen["resume_max_error"] is None:
        return {}
    evidence = {}
    for size in ("blunder", "book"):
        pair = report["fits"].get(size, {})
        if set(pair) != {"baseline", winner}:
            continue
        a, b = pair[winner], pair["baseline"]
        if (a["init"] != b["init"] or a["params"] != b["params"] or any(
                row["size"] != size or row["positions"] != 500_000 or row["steps"] != 977
                or not 0 < row["update_s"] <= row["fit_s"] <= PILOT_S for row in pair.values())):
            raise ValueError("Mismatched complete fits")
        loss = a["dev"]["ce"] - b["dev"]["ce"]
        accuracy = (a["dev"]["hits"] - b["dev"]["hits"]) / 8192
        speed = b["fit_s"] / a["fit_s"]
        evidence[size] = dict(speedup=speed, ce_delta=loss, hit_delta=accuracy,
                              repeat=speed >= 1.05 and loss <= .01 and accuracy >= -.01)
    return evidence


def nominate(screen, request):
    """Pick just the provisional winner, using the measured source and verified inputs."""
    original = read(screen / "request.json")
    report = read(screen / "result.json")
    if original != request or report["job"] != request["job"]:
        raise ValueError("Expected a matching original kernel screen")
    measurements = report["screen"]
    winner = shortlist(ratios(measurements["timings"]))
    if not winner or winner != measurements["winner"]:
        raise ValueError("Different kernel screen outcome")
    decision = qualify(report)
    if decision != read(screen / "decision.json") or not any(v["repeat"] for v in decision.values()):
        raise ValueError("No improvement to repeat")
    return winner


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--pilot", required=True, type=Path)
    p.add_argument("--gpu", choices=tuple(GPUS), required=True)
    trial = p.add_mutually_exclusive_group()
    trial.add_argument("--repeat", type=Path, help="Directory of a completed six-way kernel screen")
    trial.add_argument("--host-cores", type=int, choices=(2, 4), help="Profile CUDA graph settings")
    trial.add_argument("--share", choices=("first", "repeat"), help="Pair two training processes per GPU")
    trial.add_argument("--graph", choices=("first", "repeat"), help="Replay the whole training step in CUDA")
    trial.add_argument("--tune", choices=("first", "repeat"), help="Measure torch graph operator variants on B200")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    work = args.work.resolve()
    root = work / "v63"
    if args.execute and (not args.out or not args.out.resolve().is_relative_to(root)):
        p.error("Supply a fresh --out directory in WORK/v63 for a paid trial")
    import modal
    if modal.__version__ != SDK:
        p.error(f"Expected modal=={SDK}")
    with tempfile.TemporaryDirectory(dir=root) as folder:
        temp = Path(folder)
        source = sources(ROOT, temp / "baseline")
        mode, export = calibrated(args.pilot, source, args.gpu)
        files, teacher = inputs(work, args.pilot, temp, export)
        code = temp / "code"
        stamp = sources(ROOT, code, cuda_probe=True)
        for name in ("cuda_probe", "cuda_ops", "batched_muon", "cuda_relative"):
            if not (code / f"benchmarks/training/rev2_{name}.py").is_file():
                raise ValueError("Missing committed kernel sources")
        job = dict(gpu=args.gpu, mode=mode, teacher=teacher)
        request = dict(source=source, probe_source=stamp, pilot=digest(args.pilot / "result.json"),
                       inventory=inventory(files), job=job, seconds=PILOT_S,
                       planned_usd=(GPUS[args.gpu] + HOST) * (PILOT_S + 5))
        if args.repeat:
            winner = nominate(args.repeat, request)
            code = temp / "repeat"
            stamp = sources(ROOT, code, cuda_repeat=True)
            if not (code / "benchmarks/training/rev2_cuda_repeat.py").is_file():
                raise ValueError("Missing repeat worker")
            job = dict(job, seed=6391, implementation=winner)
            request.update(job=job, repeat_source=stamp, screen_sha256=digest(args.repeat / "result.json"))
        options = dict(probe_gpu=args.gpu, cuda_repeat=bool(args.repeat))
        if args.host_cores:
            code = temp / "host"
            stamp = sources(ROOT, code, cuda_host=True)
            if not (code / "benchmarks/training/rev2_cuda_host.py").exists():
                raise ValueError("Missing host benchmark")
            job = dict(job, seed=6392, cores=args.host_cores)
            host = HOST + (args.host_cores - 2) * .0000131
            request.update(job=job, host_source=stamp, planned_usd=(GPUS[args.gpu] + host) * (PILOT_S + 5))
            options.update(host_cores=args.host_cores)
        if args.share:
            code = temp / "share"
            stamp = sources(ROOT, code, cuda_share=True)
            if not (code / "benchmarks/training/rev2_cuda_share.py").exists():
                raise ValueError("Missing concurrent fit benchmark")
            again = args.share == "repeat"
            job = dict(job, seeds=[6395, 6396] if again else [6393, 6394], repeat=again, cores=4)
            host = HOST + 2 * .0000131
            request.update(job=job, share_source=stamp, planned_usd=(GPUS[args.gpu] + host) * (PILOT_S + 5))
            options.update(cuda_share=True)
        if args.graph or args.tune:
            code = temp / "graph"
            stamp = sources(ROOT, code, torch_graph=True, torch_tune=bool(args.tune))
            required = ("training/rev2_torch_probe", "training/rev2_torch_steps", "models/rev2_torch",
                        "training/rev2_torch_optimizer")
            if args.tune:
                if args.gpu != "B200":
                    raise ValueError("Operator comparison currently calibrated on B200")
                required += ("training/rev2_torch_tune", "models/rev2_torch_fast", "models/rev2_torch_relative")
            if not all((code / "benchmarks" / (k + ".py")).is_file() for k in required):
                raise ValueError("Missing graph benchmark or Torch implementation")
            again = (args.graph or args.tune) == "repeat"
            job = dict(job, seed=(6401 if args.tune else 6397) + int(again), repeat=again,
                       sizes=["book", "blunder"] if again else ["blunder", "book"])
            request.update(job=job, graph_source=stamp, torch="2.9.1", safetensors="0.6.2", packaging="25.0")
            options.update(torch_graph=True, torch_tune=bool(args.tune))
        print(job, "limit", request["planned_usd"], "USD", stamp, flush=True)
        if not args.execute:
            make_app(modal, code, modal.Volume.from_name("gep-kernel-dry-run"), **options)
            print("Offline check only")
            return
        out = args.out.resolve()
        stops = [out / "STOP", root / "control/STOP", work / "v62/control/STOP"]
        check_stop(stops)
        out.mkdir(parents=True, exist_ok=False)
        save(out / "request.json", request)
        with modal.enable_output(), modal.Volume.ephemeral() as vol:
            with vol.batch_upload() as batch:
                for name, path in files.items():
                    check_stop(stops)
                    batch.put_file(path, "/" + name)
            check_stop(stops)
            app, workers, _ = make_app(modal, code, vol, **options)
            with app.run():
                result = controlled(workers[args.gpu], stops)(job, request["inventory"], time.time() + PILOT_S)
            if result["job"] != job or not 0 < result["elapsed_s"] <= PILOT_S:
                raise ValueError("Wrong trial received")
            save(out / "result.json", result)
            if args.tune:
                print("Operator comparison", result["decisions"])
                return
            if args.graph:
                print("Update speed only", result["comparisons"])
                return
            if args.share:
                print("Paired throughput", result["results"])
                return
            if args.host_cores:
                print("Host timing only", result["winner"], result["estimates"])
                return
            summary = qualify(result)
            save(out / "decision.json", summary)
            print("Repeat candidates", summary)


if __name__ == "__main__":
    main()
