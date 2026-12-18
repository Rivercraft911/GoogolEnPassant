"""Run one local stage of the frozen two-size Rev 2 confirmation.

The fit stage uses the Mac GPU. Fleet fits come from a separate rev2_fleet run.
CPU stages can follow finished pairs with --wait or process available pairs
with --ready. The verify stage checks checkpoints without opening any books.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
import time

from benchmarks.evaluation.rev2_matches import L1, PAWN, aggregate, digest, read, run, stockfish
from benchmarks.reporting.rev2_comparison import check_match
from benchmarks.reporting.rev2_gate import (ARCHIVE, LIMITS, SCHEDULE, SNAPSHOTS, check_fit,
                                             contract_data, inputs, locked_teacher)


def order(spec, sizes):
    """Interleave widths. Reverse fit order in the middle replicate."""
    for j in range(3):
        for size in sizes:
            seed = spec["seeds"][size][j]
            arms = dict(archive=ARCHIVE, candidate=spec["candidate"])
            if j == 1:
                arms = dict(reversed(list(arms.items())))
            yield size, seed, arms


@contextmanager
def trainer_lock(work):
    import fcntl
    path = work / "v27/control/gpu.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def checkpoint(path, wait, check):
    marker = path.with_suffix(".json")
    while not marker.exists():
        check()
        if not wait:
            raise FileNotFoundError(marker)
        time.sleep(15)
    check()
    record = read(marker)
    if digest(path) != record["weights_sha256"]:
        raise ValueError(f"Incorrect checkpoint digest for {path}")
    return record


def transfer(work, root, spec, size, seed, path, check, *, arm="candidate", engine=None):
    book = root / "openings/transfer.json"
    if digest(book) != spec["openings"]["transfer"]:
        raise ValueError("Different transfer book")
    opponents = {
        "release": (work.parent / "releases/v1.0.0" / f"{size}.safetensors", spec["releases"][size]),
        "pawn": (work / "weights/pawn-1m.safetensors", PAWN),
        "l1": (work / "v23/kilroy/weights.safetensors", L1),
    }
    budgets = {}
    if engine:
        from benchmarks.data.rev2_suites import STOCKFISH
        budgets = {f"stockfish-{n}": n for n in (64, 1024)}
        opponents = {key: (engine, STOCKFISH) for key in budgets}
    for key, (opponent, sha) in opponents.items():
        check()
        if digest(opponent) != sha:
            raise ValueError(f"Wrong file for {key}")
        label = size if arm == "candidate" else f"{size}-{arm}"
        folder = root / "matches/transfer" / f"{label}-{key}"
        if engine:
            result = stockfish(path, opponent, book, folder / str(seed),
                               nodes=budgets[key], check=check)
        else:
            result = run(path, opponent, book, folder / str(seed))
        print(label, seed, key, result["score"], result["paired_bootstrap_95pct"], flush=True)
        if seed == spec["seeds"][size][-1]:
            report = aggregate([folder / str(s) for s in spec["seeds"][size]], book, folder / "pooled")
            print(label, key, "pooled", report["score"], report["paired_bootstrap_95pct"], flush=True)


def suites(root, spec, size, seed, pair, check):
    """Keep the three supplemental suites independent of the primary grade."""
    folder = root / "suites"
    manifest = folder / "manifest.json"
    if digest(manifest) != spec["suites_sha256"]:
        raise ValueError("Different supplemental suites")
    books = read(manifest)["suites"]
    for name in ("realistic", "balanced", "chaotic"):
        check()
        book = folder / f"{name}.json"
        if digest(book) != books[name]["sha256"] or len(read(book)) != 128:
            raise ValueError(f"Unexpected {name} openings")
        out = root / "matches/suites" / f"{size}-{name}"
        result = run(pair["candidate"], pair["archive"], book, out / str(seed))
        print(size, seed, name, result["score"], flush=True)
        if seed == spec["seeds"][size][-1]:
            paths = [out / str(s) for s in spec["seeds"][size]]
            report = aggregate(paths, book, out / "pooled", group_plies=4)
            if report["grouped"]["families"] != books[name]["families"]:
                raise ValueError("Disagreement on early opening groups")
            print(size, name, "pooled", report["score"], report["grouped"], flush=True)


def execute(work, contract, stage, sizes, wait, stop, until, engine=None, contract_sha256=None, ready=False):
    import mlx.core as mx
    spec = contract_data(contract, contract_sha256)
    if stage == "fit" and any(spec.get("backends", {}).get(s, {}).get("gpu") for s in sizes):
        raise ValueError("Use rev2_fleet for GPU sizes. Select only Mac sizes for --stage fit")
    if ready and (stage not in ("verify", "matches", "panels") or wait):
        raise ValueError("Use --ready alone with verify, matches or panels")
    mx.set_default_device(mx.gpu if stage == "fit" else mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    from benchmarks.evaluation.rev2_guardrails import score
    from benchmarks.training.rev2 import fit

    root = work / "v61"
    stops = [work / "v27/control/STOP", root / "control/STOP", root / "STOP",
             work / "v62/control/STOP", work / "v63/control/STOP", *stop]

    def check():
        if any(p.exists() for p in stops) or (until and time.time() >= until):
            raise SystemExit("Stop requested or time limit reached")

    check()
    data = {size: inputs(root, spec, size, verify_book=False) for size in sizes}
    teacher = locked_teacher(spec, data[sizes[0]][2])
    dev = work / "v59/panel/dev.npz"
    for size, seed, arms in order(spec, sizes):
        _, book, shards, dev_hash = data[size]
        pair = {a: root / "runs/confirm" / f"{size}-{a}-{seed}" / "model.safetensors" for a in arms}
        if ready and not all(p.with_suffix(".json").exists() for p in pair.values()):
            print("Waiting for pair", size, seed, flush=True)
            continue
        records = {}
        for arm, recipe in arms.items():
            check()
            weights = pair[arm]
            folder = weights.parent
            print(time.ctime(), stage, folder.name, flush=True)
            if stage == "fit":
                fit(root / "data/manifest20.json", dev, folder, size=size, seed=seed, **recipe,
                    positions=SCHEDULE["positions"], batch=SCHEDULE["batch"], warmup=SCHEDULE["warmup"],
                    snapshots=SNAPSHOTS, check=check)
            row = checkpoint(weights, wait, check)
            check_fit(spec, folder, row, size, seed, arm, shards, dev_hash, teacher, complete=False)
            records[arm] = row
            mx.clear_cache()
        check_match(records["candidate"], records["archive"])
        check()
        for arm, weights in pair.items():
            folder = weights.parent
            check()
            if stage == "panels":
                out = root / "guards/confirm" / (folder.name + ".json")
                if not out.exists():
                    score(work, weights, out)
                if read(out)["weights_sha256"] != records[arm]["weights_sha256"]:
                    raise ValueError("Different guardrail checkpoint")
            elif stage in ("transfer", "stockfish"):
                transfer(work, root, spec, size, seed, weights, check, arm=arm, engine=engine)
            mx.clear_cache()
        if stage == "matches":
            if digest(book) != spec["openings"][size]:
                raise ValueError("Wrong opening book")
            report = run(pair["candidate"], pair["archive"], book,
                         root / "matches/confirm" / f"{size}-{seed}")
            print(size, seed, report["score"], report["paired_bootstrap_95pct"], flush=True)
        elif stage == "suites":
            suites(root, spec, size, seed, pair, check)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "contract"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--stage", choices=("fit", "verify", "matches", "panels", "transfer", "stockfish", "suites"),
                   required=True)
    p.add_argument("--contract-sha256", help="Required for a backend-pinned freeze")
    p.add_argument("--ready", action="store_true", help="Check or grade only published seed pairs")
    p.add_argument("--engine", type=Path, help="Pinned Stockfish 19 binary for --stage stockfish")
    p.add_argument("--sizes", choices=tuple(LIMITS), nargs="+", default=list(LIMITS))
    p.add_argument("--wait", action="store_true")
    p.add_argument("--stop", type=Path, action="append", default=[])
    p.add_argument("--until", type=float, help="Optional Unix time to stop before the next step")
    args = p.parse_args()
    if (args.stage == "stockfish") != bool(args.engine):
        p.error("Use --engine only with --stage stockfish and supply both together")
    if len(args.sizes) != len(set(args.sizes)):
        p.error("Choose each size once")
    args.work = args.work.resolve()
    if args.stage == "fit":
        with trainer_lock(args.work):
            execute(**vars(args))
    else:
        execute(**vars(args))


if __name__ == "__main__":
    main()
