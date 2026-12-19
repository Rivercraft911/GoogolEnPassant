"""Compare all three sizes after exactly the same short training schedule on Metal."""

import argparse
from pathlib import Path

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_gate as gate
from benchmarks.training import rev2_release_budget as budget

SIZES = {"holyhell": 9_882_134, "book": 982_214, "blunder": 469_142}
DIRECT = (("holyhell", "book"), ("book", "blunder"), ("holyhell", "blunder"))
RECIPE = dict(variant="echo", blend=.8, method="raw", auxiliary="none")
SIZE_PLAN = "ae19a0d8b6ea78211b170e8788ac26e0129840f556e589e1114526d84fdcbb2d"


def schedule(size):
    if size not in SIZES:
        raise ValueError("Unknown model")
    return dict(budget.schedule("holyhell"), size=size)


def folder(root, size):
    if size == "holyhell":
        return root.parents[1] / "release-budget" / root.name / "holy-candidate"
    return root / size


def verify(player, size, pin, shards, orders):
    receipt = read(player / "receipt.json")
    for name, key in (("request.json", "request"), ("model.json", "model"),
                      ("model.safetensors", "weights"), ("predictions.npz", "predictions")):
        check(player / name, receipt[key])
    request, meta = read(player / "request.json"), read(player / "model.json")
    plan = schedule(size)
    expected = dict(contract=pin, recipe=RECIPE, archive=gate.MANIFEST, device="metal",
                    schedule=plan, orders=orders, teacher=gate.L1)
    match = dict(size=size, seed=plan["seed"], positions=1_000_000, steps=1954, batch=512,
                 warmup=256, optimizer="muon", precision="bf16", passes=2, variant="echo", blend=.8,
                 params=SIZES[size], shards=shards, weights_sha256=receipt["weights"],
                 predictions_sha256=receipt["predictions"], init=request["initial"]["common"])
    if (any(request.get(k) != v for k, v in expected.items())
            or any(meta.get(k) != v for k, v in match.items())
            or [r["order"] for r in meta["curve"]] != orders
            or meta.get("auxiliary", "none") != "none" or meta.get("teacher_adjustment", "raw") != "raw"):
        raise ValueError("Different short schedule, recipe or source data")
    return meta


def fit(work, root, spec, source, orders, guard):
    from benchmarks.models.rev2 import build
    from benchmarks.training.rev2_confirm import trainer_lock
    import mlx.core as mx

    with trainer_lock(work):
        for name in ("book", "blunder"):
            guard()
            plan = schedule(name)
            start = budget.initial(lambda: build(name, "echo"), plan["seed"])
            if start["params"] != SIZES[name]:
                raise ValueError("Changed parameter count")
            budget.fit_stage(work, folder(root, name), spec, source, RECIPE, plan, orders, start,
                             start, "metal", guard)
            mx.clear_cache()


def design(work, pin, spec, source):
    import chess
    import mlx.core as mx
    import numpy as np
    from benchmarks.evaluation import rev2_dev_checks as dev, rev2_matches as arena, rev2_release_budget as grade
    from benchmarks.evaluation.rev2_league import opening_book
    from benchmarks.training import rev2

    sizes = read(check(work / "v63/size/plan.json", SIZE_PLAN))
    if (spec["candidate"] != RECIPE or spec["teacher_sha256"] != gate.L1 or sizes["contract"] != pin
            or spec["manifest_sha256"] != digest(source) or digest(source) != gate.MANIFEST):
        raise ValueError("Expected the 80% L1 comparison and its source data")
    shards, dev_sha = rev2.select(source, 1_000_000)
    gate.locked_teacher(spec, budget.cache.entries(read(source)["shards"]))
    check(work / budget.DEV, dev_sha)
    for rival in sizes["players"]["book"]["10"]:
        path = work / "v61/runs/confirm" / f"book-candidate-{rival['seed']}"
        check(path / "model.json", rival["metadata"])
        check(path / "model.safetensors", rival["weights"])
    for name, n in (("extra", 320), ("final", 96)):
        _, sha, families = opening_book(work, name)
        if sha != sizes["openings"][name]["sha256"] or len(families) != n:
            raise ValueError("Different opening manifest")
    code = {mod.__name__: digest(Path(mod.__file__)) for mod in (rev2, budget, dev, grade, arena)}
    return dict(contract=pin, size_plan=SIZE_PLAN, recipe=RECIPE, players=SIZES, device="metal",
                seed=6231, shards=shards, orders=budget.order_hashes(schedule("book")),
                direct=[list(pair) for pair in DIRECT], fixed_opponent=sizes["pawn"],
                book10=sizes["players"]["book"]["10"], panels=dev.SOURCES, role="development",
                mlx=mx.__version__, numpy=np.__version__, chess=chess.__version__,
                code=dict(code, study=digest(Path(__file__))))


def grade(work, root, plan, guard):
    from benchmarks.evaluation import rev2_dev_checks as dev, rev2_matches as arena
    from benchmarks.evaluation.rev2_league import RIVALS, opening_book
    from benchmarks.evaluation.rev2_release_budget import games
    from benchmarks.reporting.rev2_comparison import paired

    tests = dev.panels(work)
    protocol = {k: plan[k] for k in ("mlx", "numpy", "chess")}
    protocol.update(device="cpu", sources=dev.SOURCES, evaluator=digest(Path(dev.__file__)))
    stats, scores, players, cases, deltas = {}, {}, {}, {}, {}
    for size in SIZES:
        guard()
        path = folder(root, size)
        meta = verify(path, size, root.name, plan["shards"], plan["orders"])
        if meta["mlx"] != plan["mlx"]:
            raise ValueError("Different training runtime")
        players[size] = path / "model.safetensors"
        stats[size], cases[size] = dev.score(path, meta, tests, root / "panels", protocol)
    players["pawn"] = check(work / RIVALS["pawn"][0], plan["fixed_opponent"])
    for a, b in DIRECT:
        guard()
        key = f"{a}-vs-{b}"
        deltas[key] = {k: paired([v], [cases[b][k]]) for k, v in cases[a].items()}
        book, sha, families = opening_book(work, "extra")
        scores[key] = games(players[a], players[b], book, sha, len(families), root / key)
    book, sha, families = opening_book(work, "final")
    for size in SIZES:
        guard()
        key = f"{size}-vs-pawn"
        scores[key] = games(players[size], players["pawn"], book, sha, len(families), root / key)
    folders = []
    for rival in plan["book10"]:
        guard()
        path = work / "v61/runs/confirm" / f"book-candidate-{rival['seed']}"
        check(path / "model.json", rival["metadata"])
        weights = check(path / "model.safetensors", rival["weights"])
        folders.append(root / "book10-vs-holyhell" / str(rival["seed"]))
        arena.run(weights, players["holyhell"], check(book, sha), folders[-1])
    pooled = arena.aggregate(folders, book, folders[0].parent / "paired", group_plies=4)
    if (pooled["games"] != 576 or any(r["opponent"]["weights_sha256"] != stats["holyhell"]["weights"]
            for r in pooled["by_run"]) or sorted(r["candidate"]["weights_sha256"] for r in pooled["by_run"])
            != sorted(r["weights"] for r in plan["book10"])):
        raise ValueError("Wrong 10M comparison")
    fields = ("games", "wins", "draws", "losses", "incomplete", "observed_score_bounds",
              "grouped", "openings_sha256")
    scores["book10-vs-holyhell"] = {k: pooled[k] for k in fields}
    return dict(players=stats, scores=scores, deltas=deltas)


def main():
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "fit", "grade"))
    for name in ("work", "contract"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--plan-sha256")
    args = parser.parse_args()
    if bool(args.plan_sha256) == (args.stage == "plan"):
        parser.error("Use the original plan digest for fit and grade")
    mx.set_default_device(mx.gpu if args.stage == "fit" else mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    work = args.work.resolve()
    pin = args.contract_sha256
    spec = gate.contract_data(args.contract, pin)
    root = work / "v63/short" / pin
    source = work / "v61/data/manifest20.json"

    def guard():
        if any((path / "STOP").exists() for path in (root, work/"v61/control", work/"v63/control",
                                                     work/"v27/control", root.parents[1]/"release-budget"/pin)):
            raise SystemExit("Stop requested")

    guard()
    with budget.stage_lock(root):
        lock = root / "plan.json"
        plan = design(work, pin, spec, source)
        if args.stage == "plan":
            save(lock, plan)
            print("Plan", digest(lock))
            return
        if plan != read(check(lock, args.plan_sha256)):
            raise ValueError("Different short comparison plan")
        if args.stage == "fit":
            fit(work, root, spec, source, plan["orders"], guard)
            return
        result = grade(work, root, plan, guard)
        guard()
        check(lock, args.plan_sha256)
        save(root / "report.json", dict(plan=args.plan_sha256, **result))
        print("Grade", digest(root / "report.json"))


if __name__ == "__main__":
    main()
