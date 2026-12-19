"""Evaluate 1, 2, 3 and 4 uses of the same Echo blocks on the confirmed two-pass players."""

import argparse
from pathlib import Path

import chess
import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as dev, rev2_matches as arena
from benchmarks.evaluation.rev2_league import opening_book
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.selfplay.half_arena import choices
from benchmarks.training.rev2 import load_model
from benchmarks.training.rev2_short import SIZE_PLAN

PANEL = "de61b49fee1d30e72ede13458e2d4a20113e32817e4acb11538fca41c9f072a9"
DEPTHS = (3, 4, 1)
SIZES = ("book", "blunder")


def override(model, passes, evaluate):
    """Override the recurrence on one verified in-memory player only."""
    if model.passes != 2 or type(passes) is not int or passes not in (2, *DEPTHS):
        raise ValueError("Expected the original two-pass model and a requested test depth")
    model.passes = passes
    try:
        return evaluate(model)
    finally:
        model.passes = 2


def design(work):
    size = work / "v63/size"
    plan = read(check(size / "plan.json", SIZE_PLAN))
    panels = read(check(size / "panels.json", PANEL))
    book, sha, families = opening_book(work, "extra")
    if (sha != plan["openings"]["extra"]["sha256"] or len(set(families)) != len(families)
            or len(families) != 320 or panels["plan"] != SIZE_PLAN):
        raise ValueError("Changed development reference")
    players, paths = {}, {}
    for name in SIZES:
        players[name] = plan["players"][name]["10"]
        paths[name] = []
        for item, stats in zip(players[name], panels["players"][name]["10"], strict=True):
            path = work / "v61/runs/confirm" / f"{name}-candidate-{item['seed']}"
            meta = read(check(path/"model.json", item["metadata"]))
            if (len(players[name]) != 3 or stats["weights"] != item["weights"] or meta["variant"] != "echo"
                    or meta["passes"] != 2 or meta["positions"] != 10_000_000 or meta["size"] != name
                    or meta["blend"] != .8 or item["weights"] != meta["weights_sha256"]):
                raise ValueError("Wrong checkpoint")
            paths[name].append(check(path/"model.safetensors", item["weights"]))
    spec = dict(players=players, size_plan=SIZE_PLAN, panel=PANEL, openings=sha, families=320,
                trained_passes=2, eval_passes=list(DEPTHS), cap=320, role="development", device="cpu",
                mlx=mx.__version__, chess=chess.__version__, numpy=np.__version__, code=digest(Path(__file__)),
                evaluator=digest(Path(dev.__file__)), arena=digest(Path(arena.__file__)))
    return spec, paths, book


def flipped(bounds):
    return [1-bounds[1], 1-bounds[0]]


def challenger(result, depth, members):
    """The game recorder seats the original model first. Report altered depth first."""
    runs = result["by_run"]
    if (depth not in DEPTHS or result["games"] != 1920 or result["grouped"]["families"] != 320
            or len(runs) != len(members) or len(members) != 3):
        raise ValueError("Incomplete depth comparison")
    for game, ref in zip(runs, members, strict=True):
        a, b = game["candidate"], game["opponent"]
        if (a["seed"] != ref["seed"] or a["weights_sha256"] != ref["weights"]
                or a["metadata_sha256"] != ref["metadata"] or a["passes"] != 2 or game["games"] != 640
                or b != dict(a, passes=depth, trained_passes=2)):
            raise ValueError("Expected the same weights on both sides")
    return dict(wins=result["losses"], losses=result["wins"], draws=result["draws"], games=result["games"],
                incomplete=result["incomplete"], bounds=flipped(result["observed_score_bounds"]),
                ci95=flipped(result["grouped"]["paired_bootstrap_95pct"]),
                seeds=[flipped(r["observed_score_bounds"]) for r in runs],
                receipts=[r["summary_sha256"] for r in runs])


def games(out, spec, paths, book, guard):
    results = {}
    for depth in DEPTHS:
        for name in SIZES:
            root = out / f"{name}-{depth}"
            folders = []
            for path, ref in zip(paths[name], spec["players"][name], strict=True):
                guard()
                model = load_model(check(path, ref["weights"]))
                base = dict(arena.load(path)[1])
                opponent = dict(base, passes=depth, trained_passes=2)
                folder = root / str(ref["seed"])
                folders.append(folder)

                def play(player):
                    def policy(boards):
                        guard()
                        return list(choices(player, boards))

                    return arena._play(path, policy, opponent, check(book, spec["openings"]), folder, spec["cap"],
                                       "Same weights, opponent changes passes only. Greedy, queen, claims, no search.")

                override(model, depth, play)
            totals = arena.aggregate(folders, book, root/"paired", group_plies=4)
            result = challenger(totals, depth, spec["players"][name])
            results.setdefault(name, {})[str(depth)] = result
            print(name, depth, result["bounds"], result["ci95"], flush=True)
    return results


def panels(work, out, spec, paths, guard):
    tests = dev.panels(work)
    base = dict(sources=dev.SOURCES, evaluator=spec["evaluator"], device="cpu", mlx=mx.__version__,
                numpy=np.__version__, chess=chess.__version__)
    original = work/"v63/size"
    expected = read(check(original/"panels.json", PANEL))["players"]
    results, arrays = {}, {}
    for depth in (2, *DEPTHS):
        for name in SIZES:
            stats, cases = [], []
            for path in paths[name]:
                guard()
                cache = original if depth == 2 else out
                protocol = base if depth == 2 else dict(base, eval_passes=depth, study=spec["code"])
                methods = {k: (lambda model, fn=f: override(model, depth, fn)) for k, f in tests.items()}
                record, data = dev.score(path.parent, read(path.with_suffix(".json")), methods, cache/"panels", protocol)
                stats.append(record)
                cases.append(data)
            values = {k: np.array([v[k] for v in cases], dtype=float) for k in cases[0]}
            if depth == 2:
                if stats != expected[name]["10"]:
                    raise ValueError("Different baseline panel")
                arrays[name] = values
            item = {k: paired(v, arrays[name][k]) for k, v in values.items()}
            x, y = values["puzzles"], arrays[name]["puzzles"]
            item["puzzles"].update(gained=((x-y)>0).sum(1).tolist(), lost=((x-y)<0).sum(1).tolist())
            results.setdefault(name, {})[str(depth)] = item
            print(name, depth, {k: round(v["candidate"], 5) for k, v in item.items()}, flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("stage", choices=("plan", "games", "panels"))
    p.add_argument("--plan-sha256")
    args = p.parse_args()
    if bool(args.plan_sha256) == (args.stage == "plan"):
        p.error("Use the original plan digest to evaluate")
    work = args.work.resolve()
    root = work/"v63/passes"
    root.mkdir(exist_ok=True)
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    spec, paths, book = design(work)

    def guard():
        if any(p.exists() for p in (root/"STOP", work/"v63/control/STOP", work/"v27/control/STOP")):
            raise SystemExit("Stop requested")

    guard()
    plan = root/"plan.json"
    if args.stage == "plan":
        save(plan, spec)
        print("Verified", digest(plan))
        return
    if read(check(plan, args.plan_sha256)) != spec:
        raise ValueError("Different depth study")
    data = (games(root, spec, paths, book, guard) if args.stage == "games"
            else panels(work, root, spec, paths, guard))
    guard()
    check(plan, args.plan_sha256)
    save(root / f"{args.stage}.json", dict(plan=args.plan_sha256, results=data))


if __name__ == "__main__":
    main()
