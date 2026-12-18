"""CPU development games, matched inference timing and common-time loss for Rev 2.

Use a frozen confirmation for cost or curves, or a two-seed development roster
for the V27 comparison. Either source supports latency. No qualification books.
"""
import argparse
import hashlib
from pathlib import Path
import platform
import time

import chess
import numpy as np

from benchmarks.data.rev2_bundle import DEVELOPMENT
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as matches
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.rev2_quality import stamp
from benchmarks.reporting import rev2_diagnostics as diagnostics, rev2_gate as gate
from benchmarks.reporting.rev2_comparison import check_match, paired


MILLION = 1_000_000
STARTS = 128
OLD = Path(__file__).resolve().parents[1] / "results/v61-first-seed.json"


def probes(row):
    curve = row["curve"]
    times = np.array([r["train_s"] for r in curve], dtype=float)
    if (not np.isfinite(times).all() or (times <= 0).any() or not np.isclose(times.sum(), row["train_s"])
            or curve[-1].get("dev") != row["dev"]):
        raise ValueError("Incomplete update timing or final development observation")
    points = [dict(positions=r["positions"], seconds=float(t), ce=r["dev"]["ce"])
              for r, t in zip(curve, times.cumsum(), strict=True) if "dev" in r]
    if not all(np.isfinite(p["ce"]) and p["ce"] >= 0 for p in points):
        raise ValueError("Invalid development loss")
    return points


def cost(candidate, archive, data, recipe):
    """Charge all generated shards up front, even when the teacher fades out early."""
    check_match(candidate, archive)
    entries = data["shards"]
    if (archive["blend"] or [{k: s[k] for k in ("file", "rows", "sha256")} for s in entries]
            != candidate["shards"]):
        raise ValueError("Wrong archive control or timing manifest")
    if candidate.get("labels_sha256"):
        labels = read(check(Path(recipe["label_manifest"]), candidate["labels_sha256"]))
        if (labels["export"] != candidate["teacher_export"]
                or [s["source_sha256"] for s in labels["shards"]] != [s["sha256"] for s in entries]):
            raise ValueError("Different external teacher or shard order")
        entries = labels["shards"]
        source = "BT4 label generation including I/O and validation"
    else:
        source = "L1-long inference" if candidate["blend"] else "No teacher"
    seconds = np.array([s["seconds"] for s in entries], dtype=float)
    if not np.isfinite(seconds).all() or (seconds <= 0).any():
        raise ValueError("Invalid teacher times")
    full = float(seconds.sum()) if candidate["blend"] else 0.
    used = [r.get("teacher_share", candidate["blend"]) > 0 for r in candidate["curve"]]
    a, b = probes(candidate), probes(archive)

    def compare(charge):
        end = min(a[-1]["seconds"] + charge, b[-1]["seconds"])
        if end < max(a[0]["seconds"] + charge, b[0]["seconds"]):
            return None

        def ce(points, offset):
            return float(np.interp(end, [p["seconds"] + offset for p in points], [p["ce"] for p in points]))

        x, y = ce(a, charge), ce(b, 0.)
        return dict(seconds=end, candidate=x, archive=y, change=x - y, charge_s=charge)

    return dict(seed=candidate["seed"], source=source, teacher_s=full, shared_charge_s=full / 6,
                used_shards_s=float(seconds[used].sum()),
                candidate_updates_s=candidate["train_s"], archive_updates_s=archive["train_s"],
                candidate_curve=a, archive_curve=b, updates=compare(0.), single=compare(full),
                shared_six=compare(full / 6))


def development(work):
    book = check(work / "v61/openings/dev.json", DEVELOPMENT)
    if len(matches.book(book)) != STARTS:
        raise ValueError("Unexpected number of development openings")
    return book


def v27(work):
    baseline = read(OLD)["v27"]
    path = work / "v27/runs/echo-2701/model-10000000.safetensors"
    row = read(path.with_suffix(".json"))
    if (row.get("inference", row["model"]) != "echo" or row["model"] != "echo"
            or row["weights_sha256"] != baseline["weights"] or row["seed"] != baseline["seed"]
            or row["seed"] != 2701 or row["seen"] != baseline["positions"] or row["seen"] != 10*MILLION):
        raise ValueError("Wrong V27 Blunder baseline")
    return check(path, baseline["weights"])


def snapshots(pair, million):
    from benchmarks.training.rev2_tournament import verify_snapshots
    from benchmarks.training.rev2_worker import artifacts

    paths = {}
    for arm, (folder, row) in pair.items():
        _, files = artifacts(folder, gate.SNAPSHOTS)
        verify_snapshots(files, gate.SNAPSHOTS, row)
        mark = million * MILLION
        if mark != row["positions"]:
            if mark not in gate.SNAPSHOTS:
                raise ValueError("Unexpected snapshot")
            folder = folder / f"at-{mark}"
        paths[arm] = folder / "model.safetensors"
    return paths["candidate"], paths["archive"]


def games(out, book, opponents, guard):
    """Resume verified blocks and pool only the requested seed pairs."""
    rows, folders = [], []
    for seed, (a, b) in opponents.items():
        guard()
        folder = out / str(seed)
        result = matches.run(a, b, book, folder)
        for seat, weights in (("candidate", a), ("opponent", b)):
            check(weights, result[seat]["weights_sha256"])
            check(weights.with_suffix(".json"), result[seat]["metadata_sha256"])
        rows.append(dict(seed=seed, bounds=result["observed_score_bounds"],
                         candidate=result["candidate"], opponent=result["opponent"],
                         candidate_dev=read(a.with_suffix(".json"))["dev"],
                         opponent_dev=read(b.with_suffix(".json")).get("dev")))
        print(out.name, seed, result["observed_score_bounds"], flush=True)
        folders.append(folder)
    guard()
    pooled = out / ("pooled" if len(rows) > 1 else f"summary-{rows[0]['seed']}")
    report = matches.aggregate(folders, book, pooled)
    if report["games"] != len(rows) * 2 * STARTS or report["openings_sha256"] != DEVELOPMENT:
        raise ValueError("Incomplete development games")
    return dict(games=report["games"], bounds=report["observed_score_bounds"],
                interval=report["paired_bootstrap_95pct"], by_seed=rows, summary=digest(pooled / "summary.json"))


def latency_boards(work):
    """Use the original V61 sample in order, including the first 128 roots per phase."""
    folder = work / "v61/data/pairdev"
    histories = check(folder / "games.json", read(folder / "manifest.json")["games_sha256"])

    def replay(line):
        board = chess.Board()
        for uci in line:
            if not board.push_uci(uci):
                raise ValueError("Null move in latency sample")
        return board

    starts = [replay(line) for line in read(development(work))]
    phases = [[], []]
    for game in read(histories):
        b = replay(game["root"])
        group = phases[b.occupied.bit_count() <= 12]
        if len(group) < STARTS:
            group.append(b)
        if all(len(g) == STARTS for g in phases):
            break
    boards = starts + phases[0] + phases[1]
    if len(boards) != 3 * STARTS or any(b.outcome(claim_draw=True) for b in boards):
        raise ValueError("Missing or terminal latency boards")
    return boards


def measure(boards, players, guard):
    """Warm each player, alternate which goes first, and time the whole legal decision."""
    ns = np.zeros((2, 3, len(boards)), dtype=np.int64)
    moves = {}
    for player in players:
        for b in boards[:32]:
            if player([b])[0] not in b.legal_moves:
                raise ValueError("Illegal warmup move")
    for r in range(3):
        for j, i in enumerate(np.random.default_rng([917, r]).permutation(len(boards))):
            if j % 32 == 0:
                guard()
            for k in ((1, 0) if (i+r) % 2 else (0, 1)):
                player, batch = players[k], [boards[i]]
                start = time.perf_counter_ns()
                move = player(batch)[0]
                ns[k, r, i] = time.perf_counter_ns() - start
                if move not in boards[i].legal_moves or moves.setdefault((k, i), move) != move:
                    raise ValueError("Illegal or unstable timed decision")
    return ns


def latency(path, boards, paths, guard):
    import mlx.core as mx
    sample = hashlib.sha256("\n".join(b.fen() for b in boards).encode()).hexdigest()
    key = dict(panel=sample, batch=1, rows=len(boards), device="cpu", warmup=min(32, len(boards)),
               repeats=3, shuffle_seed=917, groups=["development", "over_12", "at_most_12"],
               platform=platform.platform(), mlx=mx.__version__, chess=chess.__version__,
               checkpoints=[dict(weights=digest(p), metadata=digest(p.with_suffix(".json"))) for p in paths])
    if not path.exists():
        players = [matches.load(p)[0] for p in paths]
        ns = measure(boards, players, guard).tolist()
        for p, expected in zip(paths, key["checkpoints"], strict=True):
            check(p, expected["weights"])
            check(p.with_suffix(".json"), expected["metadata"])
        save(path, dict(key=key, ns=ns, checksum=stamp([key, ns])))
    raw = read(path)
    values = np.asarray(raw["ns"])
    if (raw["key"] != key or raw["checksum"] != stamp([key, raw["ns"]])
            or values.shape != (2, 3, len(boards)) or values.dtype.kind != "i" or (values <= 0).any()):
        raise ValueError("Different latency inputs or invalid measurements")

    def summary(ms):
        return dict(median_ms=float(np.median(ms)), p95_ms=float(np.quantile(ms, .95)),
                    round_medians_ms=np.median(ms, axis=1).tolist(),
                    group_medians_ms=np.median(ms.reshape(3, 3, -1), axis=(0, 2)).tolist())

    a, b = values / 1e6
    info = [{k: meta[k] for k in ("size", "variant", "params", "positions", "weights_sha256")}
            for meta in (read(p.with_suffix(".json")) for p in paths)]
    return dict(candidate=dict(**summary(a), **info[0]), reference=dict(**summary(b), **info[1]),
                paired_ms=paired(a, b), raw=digest(path))


def main(argv=None):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    from benchmarks.evaluation import rev2_league as league

    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--stage", choices=("cost", "curves", "v27", "latency"), required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--contract", type=Path)
    src.add_argument("--arms", type=Path)
    p.add_argument("--contract-sha256")
    p.add_argument("--size", choices=tuple(gate.LIMITS))
    p.add_argument("--control")
    p.add_argument("--leaders", nargs="+")
    p.add_argument("--seed", type=int)
    p.add_argument("--marks", type=int, nargs="+", choices=(1, 5, 10), help="Curve checkpoints in millions")
    args = p.parse_args(argv)
    if args.marks and args.stage != "curves":
        p.error("Use --marks with curves")
    work, out = args.work.resolve(), args.out.resolve()

    def guard():
        stops = [work / v / "control/STOP" for v in ("v27", "v61", "v62", "v63")]
        if any(f.exists() for f in (*stops, work / "v61/STOP", out / "STOP")):
            raise InterruptedError("Cost checks stopped")

    guard()
    if args.contract:
        if args.stage == "v27" or not args.size or not args.contract_sha256 or args.control or args.leaders:
            p.error("Use --contract-sha256 and --size for confirmation cost, curves or latency")
        spec = gate.contract_data(args.contract, args.contract_sha256)
        if "backends" not in spec:
            p.error("Use a backend-pinned confirmation contract")
        _, pairs, inputs = diagnostics.verified(work, spec, args.size, args.seed, guard)
        control, leaders, seeds = "archive", ["candidate"], list(pairs)
        models = {a: {s: pair[a][0] / "model.safetensors" for s, pair in pairs.items()} for a in diagnostics.ARMS}
        source = dict(contract=args.contract_sha256, size=args.size, fits=inputs)
    else:
        if args.stage not in ("v27", "latency") or not args.control or args.size or args.contract_sha256:
            p.error("Use --arms and --control for 5M latency or V27 games")
        control = args.control
        models, _, seeds = league.roster(read(args.arms), control, ready=args.seed is not None)
        leaders = args.leaders or [k for k in models if k != control]
        if (not set(leaders) <= models.keys() or args.stage == "latency" and control in leaders
                or args.seed is not None and args.seed not in seeds):
            p.error("Choose available leaders and seeds. Time each leader against a different control.")
        seeds = seeds if args.seed is None else [args.seed]
        for name in {control, *leaders}:
            for seed in seeds:
                if seed not in models[name]:
                    p.error(f"Missing checkpoint for {name} seed {seed}")
                r = read(models[name][seed].with_suffix(".json"))
                if r["size"] != "blunder" or r["positions"] != 5*MILLION or "schedule_positions" in r:
                    raise ValueError("Expected final 5M Blunder fits")
        source = dict(arms=digest(args.arms))
    dest = out / (args.size or "development") / args.stage
    dest.mkdir(parents=True, exist_ok=True)
    scope = "pooled" if args.seed is None else str(args.seed)
    save(dest / f"inputs-{scope}.json", dict(source, seeds=seeds, control=control))
    if args.stage == "cost":
        data = read(check(work / "v61/data/manifest20.json", gate.MANIFEST))
        rows = [cost(pair["candidate"][1], pair["archive"][1], data, spec["candidate"]) for pair in pairs.values()]
        save(dest / f"{scope}.json", dict(source, rows=rows))
    elif args.stage == "curves":
        book = development(work)
        for mark in args.marks or (1, 5):
            opponents = {s: snapshots(pair, mark) for s, pair in pairs.items()}
            result = games(dest / f"{mark}m", book, opponents, guard)
            save(dest / f"{mark}m-{scope}.json", result)
    elif args.stage == "v27":
        book, old = development(work), v27(work)
        for name in leaders:
            result = games(dest / name, book, {s: (models[name][s], old) for s in seeds}, guard)
            save(dest / f"{name}-{scope}.json", result)
    else:
        boards = latency_boards(work)
        for name in leaders:
            for seed in seeds:
                guard()
                paths = models[name][seed], models[control][seed]
                stats = latency(dest / f"{name}-{seed}-ns.json", boards, paths, guard)
                result = dict(candidate_name=name, reference_name=control, seed=seed, **stats)
                save(dest / f"{name}-{seed}.json", result)
                mx.clear_cache()
    print("Verified", args.stage, dest, seeds, flush=True)


if __name__ == "__main__":
    main()
