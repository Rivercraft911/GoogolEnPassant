"""Summarize the paired hardware trials without staging dependencies or renting compute."""

import argparse
from pathlib import Path

from benchmarks.evaluation.rev2_league import opening_book, roster
from benchmarks.evaluation.rev2_matches import read, save, digest
from benchmarks.reporting.rev2_selection import metric, panels
from benchmarks.training.rev2_cuda_benchmark import qualify
from benchmarks.training.rev2_cuda_probe import ratios
from benchmarks.training.rev2_cuda_share import comparison
from benchmarks.training.rev2_graph_trial import SEEDS, assess, references
from benchmarks.training.rev2_torch_probe import compare
from benchmarks.training.rev2_torch_tune import compare_pair


def longer(root, folder, record):
    job = read(root / folder / "request.json")
    refs, baseline_s, stamps = references(root / "fleet-sweep", job["inventory"])
    if stamps != job["references"]:
        raise ValueError("Different MLX receipts")
    exports, score = assess(job["job"], refs, baseline_s, record)
    if score != read(root / folder / "decision.json"):
        raise ValueError("Changed 5M graph result")
    arms = read(root / "plans/graph-arms.json")
    players, ids, seeds = roster(arms, "echo")
    games = root / "league/graph-screen"
    query = read(games / "request.json")
    _, stamp, _ = opening_book(root.parent, "screen")
    if (seeds != SEEDS or query["seeds"] != seeds or query["models"] != ids
            or query["openings_sha256"] != stamp or query["control"] != "echo"):
        raise ValueError("Different game inputs")
    for name, rows in (("echo", refs), ("graph", exports)):
        for seed in seeds:
            if read(players[name][seed].with_suffix(".json")) != rows[str(seed)]:
                raise ValueError("Changed player")
    name = "graph-vs-echo"
    match = metric(games, name, read(games / "primary.json")["scores"][name], query)
    checks = panels(root / "dev-results" / name, players["graph"], players["echo"], seeds)
    return dict(**record, comparison=score, game=match, panels=checks, baselines=stamps)


def report(root, graph, tuned, full=None):
    pilot = read(root / "pilot-fp32/result.json")
    hashes = {}
    summary = dict(worker=pilot["source"], cpu_game_changes=pilot["changed_games"],
                   recovered=pilot.get("recovered", False), receipts=hashes,
                   hardware={}, kernels=[], scheduling={}, sharing=[], graphs=[], operators=[])

    def fetch(folder):
        path = root / folder
        hashes[folder] = {k: digest(path / k) for k in ("request.json", "result.json")}
        return read(path / "result.json")

    fetch("pilot-fp32")
    for gpu, record in pilot["reports"].items():
        m = record["metrics"]
        f = {k: {j: v[j] for j in ("positions", "params", "update_s", "fit_s")} for k, v in m["fits"].items()}
        summary["hardware"][gpu] = dict(device=record["device"], mlx=record["mlx"], fits=f, mode=m["mode"],
                                         teacher=m["teacher"], resume_error=m["resume_max_error"], parity=m["parity"])
    for folder in ("kernels-b200-runtime", "kernels-b200-repeat"):
        r = fetch(folder)
        screen = r["screen"]
        measured = qualify(r)
        if measured != read(root / folder / "decision.json"):
            raise ValueError("Changed kernel outcome")
        stats = {k: {j: v[j] for j in ("cold_s", "max_loss_change")} for k, v in screen["diagnostics"].items()}
        summary["kernels"].append(dict(job=r["job"], timing=ratios(screen["timings"]),
            warmup=stats, winner=screen["winner"], comparisons=measured, fits=r["fits"]))
    host = fetch("sched-b200-4")
    summary["scheduling"] = dict(cores=host["job"]["cores"], winner=host["winner"], estimates=host["estimates"],
        telemetry={k: dict(**v["telemetry"], cpu_cores=v["cpu_cores"]) for k, v in host["screens"].items()})
    for folder in ("share-b200", "share-b200-repeat"):
        r = fetch(folder)
        entry = {"job": r["job"]}
        for size, group in r["groups"].items():
            d = comparison(group)
            if r["results"][size] != d:
                raise ValueError("Changed concurrent fit outcome")
            entry[size] = dict(comparison=d, **{key: group[key] for key in ("solo", "shared")})
        summary["sharing"].append(entry)
    for folder in graph:
        r = fetch(folder)
        for size, trial in r["graph"]["fits"].items():
            if compare(r["controls"][size], trial) != r["comparisons"][size]:
                raise ValueError("Changed graph replay outcome")
        summary["graphs"].append(dict(job=r["job"], graph=r["graph"], comparisons=r["comparisons"],
                                      controls=r["controls"]))
    for folder in tuned:
        r = fetch(folder)
        for size, records in r["fits"].items():
            if compare_pair(r["screens"][size], records) != r["decisions"][size]:
                raise ValueError("Changed operator comparison")
        summary["operators"].append(dict(job=r["job"], torch=r["torch"], cuda=r["cuda"],
            relative_ok=r["relative_ok"], fits=r["fits"], comparisons=r["decisions"],
            screens={k: {j: v[j] for j in ("measured", "winner", "failures")} for k, v in r["screens"].items()}))
    if full:
        result = fetch(full)
        links = read(root / full / "request.json")["calibration"]
        if links != {k: hashes[k] for k in [*graph, *tuned]}:
            raise ValueError("Different graph or operator trials")
        summary["longer"] = longer(root, full, result)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--graph", action="append", default=[])
    p.add_argument("--tuned", action="append", default=[])
    p.add_argument("--full", help="Completed graph pair with games and public checks")
    args = p.parse_args(argv)
    save(args.out, report(args.root.resolve(), args.graph, args.tuned, args.full))


if __name__ == "__main__":
    main()
