"""Descriptive CPU checks for one completed Rev 2 seed or a complete size.

Supply --seed for one pair, or omit it to pool all three. Each stage is
independent of the qualification grade. Keep --out fixed across both sizes.
"""
import argparse
from collections import Counter
import fcntl
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_guardrails as panels, rev2_matches as matches, rev2_quality as quality
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_comparison as comparison, rev2_gate as gate, rev2_replay as replay
from gep.board import legal_moves, predict


ARMS = ("candidate", "archive")
SOURCES = {"policy": 12, "uniform": 8}
PAIRS = 128
RULES = "Greedy first maximum, queen promotions, immediate draw claims, no search"


def verified(work, spec, size, selected, guard):
    """A completed pair needs its receipts. A pooled report also needs fleet completion."""
    root = work / "v61"
    seeds, book, shards, dev = gate.inputs(root, spec, size, verify_book=False)
    if selected is not None and selected not in seeds:
        raise ValueError("Seed does not belong to this size")
    teacher = gate.locked_teacher(spec, shards)
    players, inputs = {}, []
    for seed in seeds if selected is None else [selected]:
        pair = players[seed] = {}
        for arm in ARMS:
            guard()
            folder = root / "runs/confirm" / f"{size}-{arm}-{seed}"
            row, _, _ = comparison.load(folder)
            gate.check_fit(spec, folder, row, size, seed, arm, shards, dev, teacher, complete=selected is None)
            pair[arm] = folder, row
            inputs.append(dict(arm=arm, seed=seed, variant=row["variant"], params=row["params"],
                               positions=row["positions"], metadata=digest(folder / "model.json"),
                               weights=row["weights_sha256"], predictions=row["predictions_sha256"]))
        comparison.check_match(*(pair[arm][1] for arm in ARMS))
    for arm in ARMS:
        if len({pair[arm][1]["weights_sha256"] for pair in players.values()}) != len(players):
            raise ValueError("Repeated checkpoint across seeds")
        for k in ("params", "mlx", "batching"):
            values = [pair[arm][1].get(k) for pair in players.values()]
            if any(v != values[0] for v in values):
                raise ValueError(f"Different {arm} {k} across seeds")
    return book, players, inputs


def singleton(games, models, guard):
    """Follow the recorded history even when singleton logits favor a different move."""
    counts = Counter()
    differences = []
    for game in games:
        guard()
        board = chess.Board()
        for i, uci in enumerate(game["line"]):
            if i >= game["opening_plies"]:
                arm = "candidate" if board.turn == game["candidate_white"] else "archive"
                logits, flips = predict(models[arm], [board])
                legal = legal_moves(board, flips[0])
                best, move = max(legal, key=lambda item: logits[0, item[0]])
                counts[arm] += 1
                if move.uci() != uci:
                    recorded = next(k for k, m in legal if m.uci() == uci)
                    a, b = float(logits[0, best]), float(logits[0, recorded])
                    differences.append(dict(opening=game["opening"], candidate_white=game["candidate_white"],
                                            ply=i + 1, arm=arm, recorded=uci, single=move.uci(),
                                            recorded_logit=b, single_logit=a, logit_gap=a - b))
            board.push_uci(uci)
    return dict(counts=dict(counts), differences=differences)


def audit(work, cache, size, seed, players, lines, book_sha, guard):
    import mlx.core as mx
    from benchmarks.training.rev2 import load_model
    folder = work / "v61/matches/confirm" / f"{size}-{seed}"
    manifest = read(folder / "manifest.json")
    expected = dict(openings_sha256=book_sha, cap=320, device="cpu", python_chess=chess.__version__,
                    mlx=mx.__version__, rules=RULES, block_size=matches.BLOCK)
    if any(manifest[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected primary game protocol")
    for arm, (path, row) in players.items():
        seat = manifest["candidate" if arm == "candidate" else "opponent"]
        if (seat["metadata_sha256"] != digest(path / "model.json")
                or seat["weights_sha256"] != row["weights_sha256"]):
            raise ValueError("Primary match used a different player")
    stamp = digest(folder / "summary.json")
    games, summary = matches.blocks(folder, lines, manifest)
    dest = cache / f"single-{size}-{seed}"
    dest.mkdir(exist_ok=True)
    counts, differences, models = Counter(), [], {}
    for start in range(0, len(lines), matches.BLOCK):
        guard()
        path = dest / f"block-{start:06d}.json"
        group = games[2*start:2*(start + matches.BLOCK)]
        identity = dict(summary=stamp, block=summary["blocks_sha256"][path.name])
        if not path.exists():
            if not models:
                models = {arm: load_model(p / "model.safetensors") for arm, (p, _) in players.items()}
            details = singleton(group, models, guard)
            save(path, dict(details=details, sha256=quality.stamp([identity, details])))
            print(size, seed, "audited", min(start + matches.BLOCK, len(lines)), "openings", flush=True)
        block = read(path)
        details = block["details"]
        expected = sum(len(g["line"]) - g["opening_plies"] for g in group)
        if block["sha256"] != quality.stamp([identity, details]) or sum(details["counts"].values()) != expected:
            raise ValueError("Invalid cached singleton block")
        counts.update(details["counts"])
        differences.extend(details["differences"])
    check(folder / "summary.json", stamp)
    report = dict(seed=seed, summary_sha256=stamp, decisions=counts.total(), counts=dict(counts),
                  disagreements=len(differences), exact_ties=sum(d["logit_gap"] == 0 for d in differences),
                  max_gap=max((d["logit_gap"] for d in differences), default=None), differences=differences)
    return games, report


def single(work, cache, size, players, book, book_sha, guard):
    lines = matches.book(check(book, book_sha))
    if list(map(len, lines)) != [12, 8] * PAIRS:
        raise ValueError("Expected alternating policy and random confirmation openings")
    runs, reports = [], []
    for seed, pair in players.items():
        games, row = audit(work, cache, size, seed, pair, lines, book_sha, guard)
        runs.append(games)
        reports.append(row)
    by_source = {k: matches.summarize([[g for g in run if g["opening_plies"] == n] for run in runs])
                 for k, n in SOURCES.items()}
    return dict(original=matches.summarize(runs), by_source=by_source, audits=reports,
                decisions=sum(r["decisions"] for r in reports),
                disagreements=sum(r["disagreements"] for r in reports))


def overlap(students, reference):
    result = {}
    for metric, (count, _) in gate.PANELS.items():
        keys = sorted(reference[metric])
        if len(keys) != count or any(sorted(row[metric]) != keys for row in students):
            raise ValueError("Different case IDs on the same panel")
        a = np.array([[row[metric][k] for k in keys] for row in students])
        b = np.broadcast_to([reference[metric][k] for k in keys], a.shape)
        if a.dtype != bool or b.dtype != bool:
            raise ValueError("Expected binary panel outcomes")
        new, lost = a & ~b, b & ~a
        result[metric] = dict(**comparison.paired(a, b), new=new.sum(1).tolist(), lost=lost.sum(1).tolist(),
                              both=(a & b).sum(1).tolist(), neither=(~a & ~b).sum(1).tolist(),
                              new_for_every_seed=int(new.all(0).sum()), lost_for_every_seed=int(lost.all(0).sum()))
    return result


def against_l1(work, cache, size, players, guard):
    """Replay the existing student panels and one shared L1-long reference."""
    students, reports = [], []
    for seed, pair in players.items():
        guard()
        path = work / "v61/guards/confirm" / f"{size}-candidate-{seed}.json"
        raw = read(path)
        if raw["weights_sha256"] != pair["candidate"][1]["weights_sha256"]:
            raise ValueError("Student panel comes from a different fit")
        students.append(replay.validate(work, raw))
        reports.append(digest(path))
    guard()
    path = cache / "l1-panels.json"
    with (cache / "l1-panels.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        guard()
        if not path.exists():
            model = check(work / "v23/kilroy/weights.safetensors", matches.L1)
            panels.score(work, model, path)
    report = read(path)
    if report["weights_sha256"] != matches.L1:
        raise ValueError("Invalid L1-long reference")
    reference = replay.validate(work, report)
    return dict(l1_sha256=digest(path), l1_weights_sha256=matches.L1, l1_summary=report["summary"],
                student_sha256=reports,
                vs_l1=overlap(students, reference))


def main(argv=None):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "contract", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--contract-sha256", required=True)
    p.add_argument("--size", choices=tuple(gate.LIMITS), required=True)
    p.add_argument("--seed", type=int, help="One completed pair. Omit for all three.")
    p.add_argument("--stage", choices=("single", "quality", "panels", "all"), required=True)
    p.add_argument("--workers", type=int, default=1, help="Independent single-thread Stockfish processes")
    p.add_argument("--reuse-v59", action="store_true", help="Reuse exact historical board and move grades")
    p.add_argument("--stop", type=Path, action="append", default=[])
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("Choose at least one worker")
    work, out, size = args.work.resolve(), args.out.resolve(), args.size
    stops = [work / version / "control/STOP" for version in ("v27", "v61", "v62", "v63")]

    def guard():
        if any(s.exists() for s in [*stops, work / "v61/STOP", out / "STOP", *args.stop]):
            raise InterruptedError("Diagnostics stopped")

    guard()
    spec = gate.contract_data(args.contract, args.contract_sha256)
    if "backends" not in spec:
        p.error("Expected a frozen two-size Rev 2 confirmation")
    book, players, inputs = verified(work, spec, size, args.seed, guard)
    dest = out / size / ("pooled" if args.seed is None else str(args.seed))
    cache = out / "cache"
    for directory in (dest, cache):
        directory.mkdir(parents=True, exist_ok=True)
    request = dict(contract_sha256=args.contract_sha256, mlx=mx.__version__, chess=chess.__version__,
                   diagnostics=digest(Path(__file__)), quality=digest(Path(quality.__file__)))
    save(out / "request.json", request)
    stages = dict(single=lambda: single(work, cache, size, players, book, spec["openings"][size], guard),
                  quality=lambda: quality.run(work, cache, players, guard, workers=args.workers,
                                              reuse_v59=args.reuse_v59),
                  panels=lambda: against_l1(work, cache, size, players, guard))
    for stage, run in stages.items():
        if args.stage in ("all", stage):
            guard()
            result = run()
            guard()
            check(args.contract, args.contract_sha256)
            for item in inputs:
                folder, _ = players[item["seed"]][item["arm"]]
                check(folder / "model.json", item["metadata"])
                check(folder / "model.safetensors", item["weights"])
                check(folder / "predictions.npz", item["predictions"])
            path = dest / (stage + ".json")
            save(path, dict(request=request, size=size, seeds=list(players), inputs=inputs, **result))
            print("Verified", path, flush=True)
            mx.clear_cache()


if __name__ == "__main__":
    main()
