"""Dry-run by default. Only --execute creates a temporary Modal app and uploads inputs."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from importlib.util import resolve_name
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from benchmarks.data.rev2_bundle import prepare, REFERENCE
from benchmarks.evaluation.rev2_matches import digest, read, save, L1
from benchmarks.reporting.rev2_sprint import GPUS, LANES, PILOT_USD, PILOT_S, SPRINT_S, estimate, plan
from benchmarks.training import rev2_worker
from benchmarks.training.rev2_tournament import save_games, tournament


ROOT = Path(__file__).resolve().parents[2]
SDK = "1.6.4"
PROBE = "v61/matches/teacher-dev/select/echo-6131/block-000000.json"
PROBE_SHA = "6598b531e1a43779e7910cd43f2b579ebf12d851d8f479c4e7bc21bcb7790371"


def check_stop(stops):
    if any(path.exists() for path in stops):
        raise InterruptedError("Sprint stop requested")


def controlled(function, stops):
    """Cancel live calls on a local stop or a shared deadline, including after preemption."""
    def invoke(*args):
        until = args[-1]
        check_stop(stops)
        rev2_worker.guard(until)
        call = function.spawn(*args)
        print("Submitted", getattr(call, "object_id", ""), flush=True)
        try:
            while True:
                check_stop(stops)
                rev2_worker.guard(until)
                try:
                    return call.get(timeout=max(.01, min(5., until - time.time())))
                except TimeoutError as exc:
                    # Modal signals an unfinished poll with an empty built-in TimeoutError.
                    if type(exc) is not TimeoutError or exc.args:
                        raise
        except BaseException:
            call.cancel(terminate_containers=True)
            raise
    return invoke


def sources(root, target, *, cuda_probe=False, cuda_repeat=False, cuda_host=False, cuda_share=False,
            torch_graph=False, dual=False, torch_tune=False, torch_train=False):
    """Copy only tracked worker dependencies and their licenses, outside the checkout."""
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "src/gep/*.py", "benchmarks/*.py", "licenses/*.txt"], cwd=root)
    modules = {}
    selected = set()
    for relative in tracked.decode().strip("\0").split("\0"):
        path = Path(relative)
        if path.suffix == ".txt":
            selected.add(path)
        else:
            module = relative.removeprefix("src/").removesuffix(".py").replace("/", ".")
            modules[module.removesuffix(".__init__")] = path
    pending = ["benchmarks.training.rev2_worker"]
    if cuda_probe:
        pending.append("benchmarks.training.rev2_cuda_probe")
    if cuda_repeat:
        pending.append("benchmarks.training.rev2_cuda_repeat")
    if cuda_host:
        pending.append("benchmarks.training.rev2_cuda_host")
    if cuda_share:
        pending.append("benchmarks.training.rev2_cuda_share")
    if torch_graph:
        pending.extend(["benchmarks.training.rev2_torch_probe", "benchmarks.training.rev2_torch_steps"])
    if dual:
        pending.append("benchmarks.training.rev2_dual")
    if torch_tune:
        pending.append("benchmarks.training.rev2_torch_tune")
    if torch_train:
        pending.append("benchmarks.training.rev2_graph_fit")
    while pending:
        name = pending.pop()
        if name not in modules or modules[name] in selected:
            continue
        path = modules[name]
        selected.add(path)
        parent = name.rpartition(".")[0]
        pending.append(parent)
        for node in ast.walk(ast.parse((root / path).read_text())):
            if isinstance(node, ast.Import):
                pending.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), parent)
                pending.append(base)
                pending.extend(base + "." + a.name for a in node.names)
    if Path("benchmarks/training/rev2_worker.py") not in selected:
        raise ValueError("Check the worker into Git before staging")
    h = hashlib.sha256()
    for path in sorted(selected):
        dest = target / str(path).removeprefix("src/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if (root / path).is_symlink():
            raise ValueError("Unexpected source link")
        shutil.copyfile(root / path, dest)
        h.update(str(path).encode() + b"\0" + hashlib.sha256(dest.read_bytes()).digest())
    return h.hexdigest()


def make_app(modal, code, volume, fleet=None, *, hybrid=False, label_gpu=None, probe_gpu=None,
             cuda_repeat=False, host_cores=None, cuda_share=False, torch_graph=False, dual=False,
             torch_tune=False, torch_train=False):
    """Construct function definitions locally. No resource creation or deployment."""
    if host_cores is not None and (host_cores not in (2, 4) or probe_gpu is None or cuda_repeat):
        raise ValueError("Host timing only supports two or four cores for a single GPU")
    if cuda_share and (host_cores is not None or probe_gpu is None or cuda_repeat):
        raise ValueError("Concurrency timing requires a separate single-GPU trial")
    if torch_tune and not torch_graph:
        raise ValueError("The Torch kernel benchmark requires the separate graph environment")
    if torch_train and (not torch_graph or torch_tune or probe_gpu != "B200"):
        raise ValueError("The longer graph test needs the separate B200 environment")
    if torch_graph and (probe_gpu is None or cuda_repeat or host_cores or cuda_share):
        raise ValueError("Graph replay requires a separate single-GPU trial")
    if dual and (fleet is None or cuda_repeat or probe_gpu is not None or label_gpu):
        raise ValueError("Two training processes require the standard calibrated fleet")
    if cuda_repeat and probe_gpu is None and fleet is None:
        raise ValueError("Accelerated training requires a kernel repeat or fleet")
    if hybrid and fleet is not None:
        raise ValueError("The BT4 pilot has no automatic sprint")
    app = modal.App("gep-rev2-screen")

    def image(extra):
        packages = [f"mlx[{extra}]==0.32.5", "numpy==2.2.5", "chess==1.11.2"]
        # Use the measured image for the whole fleet. On Linux the bare
        # mlx[cuda] wheel lacks the CUDA runtime headers required by its JIT.
        if extra == "cuda":
            packages.append("onnxruntime-gpu[cuda,cudnn]==1.23.2")
        base = (modal.Image.debian_slim(python_version="3.13")
                .apt_install("libgomp1", "libopenblas0-pthread")
                .pip_install(*packages)
                .env(dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                          PYTHONHASHSEED="7", PYTHONDONTWRITEBYTECODE="1",
                          **(rev2_worker.FP32_ENV if extra == "cuda" else {}))))
        if torch_graph:
            base = base.pip_install("torch==2.9.1", "safetensors==0.6.2", "packaging==25.0",
                                    extra_options="--target /opt/gep-torch")
        return base.add_local_dir(code, remote_path="/root")

    # Modal returns larger results through its object store. Blocking outbound
    # DNS also prevents the runtime from sending those files to the caller.
    resources = dict(volumes={"/inputs": volume.with_mount_options(read_only=True)},
                     include_source=False, retries=0, scaledown_window=5,
                     cpu=(2., 2.), timeout=PILOT_S if fleet is None else SPRINT_S)
    cuda = image("cuda")
    if probe_gpu is not None:
        from benchmarks.training.rev2_cuda_probe import profile
        if cuda_repeat:
            from benchmarks.training.rev2_cuda_repeat import repeat as profile
        if host_cores:
            from benchmarks.training.rev2_cuda_host import host_trial as profile
            resources["cpu"] = (float(host_cores), float(host_cores))
        if cuda_share:
            from benchmarks.training.rev2_cuda_share import share_trial as profile
            resources["cpu"] = (4., 4.)
        if torch_graph:
            from benchmarks.training.rev2_torch_probe import graph_trial as profile
        if torch_tune:
            from benchmarks.training.rev2_torch_tune import trial as profile
        if torch_train:
            from benchmarks.training.rev2_graph_fit import fit_pair as profile
        if hybrid or fleet is not None or label_gpu or probe_gpu not in GPUS:
            raise ValueError("A kernel comparison requires a single calibrated device")
        worker = app.function(image=cuda, name="profile_update", gpu=probe_gpu,
                              max_containers=1, memory=(16384, 16384), **resources)(profile)
        return app, {probe_gpu: worker}, None
    if label_gpu is not None:
        if not hybrid or label_gpu not in GPUS:
            raise ValueError("Expected a measured BT4 device")
        worker = app.function(image=cuda, name="label_shard", gpu=label_gpu, max_containers=1,
                              memory=(16384, 16384), **resources)(rev2_worker.label_shard)
        return app, {label_gpu: worker}, None
    devices = {key: 1 for key in GPUS} if fleet is None else {fleet["gpu"]: fleet["workers"]}
    fit = rev2_worker.gpu
    if dual:
        from benchmarks.training.rev2_dual import execute_pair as fit
        resources["cpu"] = (4., 4.)
    if cuda_repeat:
        from benchmarks.training.rev2_cuda_repeat import accelerated
        fit = accelerated
    workers = {key: app.function(image=cuda, name="fit_" + key.split("-")[0].rstrip("!"),
                                 gpu=key, max_containers=n, memory=(16384, 16384),
                                 **resources)(fit) for key, n in devices.items()}
    grader = app.function(image=image("cpu"), name="play", max_containers=1 if not fleet else LANES,
                          memory=(4096, 4096), **resources)(rev2_worker.grade)
    return app, workers, grader


def race(work, out, workers, grader, inventory, budget, *, hybrid=False):
    until = time.time() + PILOT_S
    reports, failures = {}, {}
    with ThreadPoolExecutor(len(workers) + 1) as pool:
        cpu = pool.submit(grader, "probe", None, None, inventory, until)
        tasks = {}
        for key, worker in workers.items():
            job = dict(stage="hybrid-pilot" if hybrid else "pilot", positions=1_000_000, gpu=key)
            tasks[pool.submit(worker, job, inventory, until)] = key
        # Persist successful timings even if the independent replay fails.
        # Never publish a proposal until the replay itself has been checked.
        for task in as_completed(tasks):
            key = tasks[task]
            try:
                report = task.result()
            except Exception as exc:
                failures[key] = str(exc)
                print(key, "failed", exc, flush=True)
                continue
            reports[key] = report
            save(out / (key.rstrip("!") + ".json"), report)
            print(key, report["metrics"], flush=True)
        result = cpu.result()
        rows = save_games(out / "probe", result, inventory["probe.json"]["sha256"],
                          REFERENCE, L1, count=32)
        old = read(work / PROBE)["games"]
        changed = sum(a != b for a, b in zip(rows, old, strict=True))
    if hybrid:
        from benchmarks.reporting.rev2_hybrid import plan as hybrid_plan
        choice = None if changed else hybrid_plan(reports, budget)
    else:
        choice = None if changed else plan(reports, result["elapsed_s"], budget)
    return dict(reports=reports, failures=failures, changed_games=changed,
                cpu_s=result["elapsed_s"], proposal=choice)


def selected(pilot, source, budget):
    data = read(pilot / "result.json")
    if data["stage"] != "pilot" or data["source"] != source or data["changed_games"]:
        raise ValueError("Pilot code or CPU replay check differs")
    choice = plan(data["reports"], data["cpu_s"], budget)
    if not choice or not choice["fits_hour"]:
        raise ValueError("No verified fleet fits the time and cost allowance")
    return choice


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--stage", choices=("pilot", "sprint", "hybrid-pilot"), default="pilot")
    p.add_argument("--pilot", type=Path, help="Completed pilot folder, required for a live sprint")
    p.add_argument("--budget", type=float, default=30., help="Total planned USD including the pilot")
    p.add_argument("--out", type=Path, help="Fresh result directory on the external drive")
    p.add_argument("--execute", action="store_true", help="Upload the listed inputs and run paid jobs")
    args = p.parse_args(argv)
    if not 8 <= args.budget <= 32 or (args.stage != "sprint" and args.pilot):
        p.error("Use a budget from 8 to 32 USD and provide --pilot only for a sprint")
    if args.execute and (not args.out or (args.stage == "sprint" and not args.pilot)):
        p.error("Execution requires --out and a completed --pilot for the sprint")
    work = args.work.resolve()
    hybrid = args.stage == "hybrid-pilot"
    root = work / ("v63" if hybrid else "v62")
    if args.out and not args.out.resolve().is_relative_to(root):
        p.error(f"Keep the results under WORK/{root.name}")
    if digest(work / PROBE) != PROBE_SHA:
        p.error("Changed reference games")
    import modal
    if modal.__version__ != SDK:
        p.error(f"Tested with modal=={SDK}")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        code = Path(tmp)
        source = sources(ROOT, code)
        fleet = selected(args.pilot, source, args.budget) if args.pilot else None
        if hybrid:
            from benchmarks.data.rev2_calibration import prepare_hybrid
            files, inventory = prepare_hybrid(work)
        else:
            files, inventory = prepare(work, 2 if args.stage == "pilot" else 10)
        request = dict(stage=args.stage, source=source, budget=args.budget, inventory=inventory, fleet=fleet)
        print("Prepared", len(files), "files totaling", sum(v["bytes"] for v in inventory.values()),
              "bytes plus source", source, flush=True)
        if not args.execute:
            volume = modal.Volume.from_name("gep-rev2-dry-run")
            if args.stage == "sprint" and not fleet:
                for key, n in zip(GPUS, (8, 4, 2), strict=True):
                    make_app(modal, code, volume, dict(gpu=key, workers=n))
                    print(key, n, "workers including calibration", round(estimate(key, n), 2), "USD")
            else:
                make_app(modal, code, volume, fleet, hybrid=hybrid)
                print(fleet or dict(pilot_usd=round(PILOT_USD, 2)))
            print("Offline check only. Nothing uploaded or started.")
            return

        out = args.out.resolve()
        stops = (work / "v62/control/STOP", root / "control/STOP", out / "STOP")
        check_stop(stops)
        out.mkdir(parents=True, exist_ok=False)
        save(out / "request.json", request)
        with modal.enable_output(), modal.Volume.ephemeral() as volume:
            with volume.batch_upload() as batch:
                for name, path in files.items():
                    check_stop(stops)
                    batch.put_file(path, "/" + name)
            check_stop(stops)
            app, workers, grader = make_app(modal, code, volume, fleet, hybrid=hybrid)
            with app.run():
                workers = {k: controlled(f, stops) for k, f in workers.items()}
                grader = controlled(grader, stops)
                if args.stage != "sprint":
                    result = race(work, out, workers, grader, inventory, args.budget, hybrid=hybrid)
                else:
                    result = tournament(out, fleet, read(files["manifest.json"]), inventory,
                                        time.time() + SPRINT_S, workers[fleet["gpu"]], grader)
            save(out / "result.json", dict(**request, **result))
        print(json.dumps({k: v for k, v in result.items() if k != "reports"}, indent=2))


if __name__ == "__main__":
    main()
