r"""Play two-seed development matches on a pinned V63 opening book.

    python -m benchmarks.evaluation.rev2_league --work ../work --arms arms.json \
        --control echo --out ../work/v63/league --pair regret shuffled

Map each arm to two model directories, e.g. {"echo": ["../work/a", "../work/b"],
"regret": {"6311": "/models/r1", "6312": "/models/r2"}}. Relative model paths
start at the repository root. Repeat the same command to verify and resume blocks.
Use separate output directories for screen and final. Each stage writes its own
JSON summary. Both score and gain bounds include every unresolved game.
"""

import argparse
from pathlib import Path
import re

import mlx.core as mx

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_suites import STOCKFISH, key_at
from benchmarks.evaluation import rev2_matches as matches
from benchmarks.reporting.rev2_comparison import check_match
from benchmarks.training.rev2_study import OPENINGS, opening_scores, paired_gain


ROOT = Path(__file__).resolve().parents[2]
EXTRA_AUDIT = "e8ef09f413c2ae0d9761238c5af5a1b757848b487a5428bb404f08b940ee427b"
RIVALS = {
    "pawn": ("weights/pawn-1m.safetensors", matches.PAWN),
    "l1": ("v23/kilroy/weights.safetensors", matches.L1),
    "stockfish64": ("v18/teacher/stockfish/stockfish-macos-universal", STOCKFISH),
}
RECIPE = ("size", "variant", "passes", "params", "positions", "batch", "steps", "warmup",
          "optimizer", "precision", "mlx", "dev_sha256", "shards", "blend", "teacher_adjustment",
          "teacher_export", "labels_sha256", "auxiliary", "auxiliary_weight",
          "schedule_positions", "schedule_steps")


def model(folder):
    """Recover a snapshot's training order from its verified parent curve."""
    folder = (ROOT / folder).resolve()
    meta = folder / "model.json"
    row = matches.read(meta)
    if (row.get("inference") != "rev2" or "arm" in row or type(row.get("seed")) is not int
            or not row.get("shards")):
        raise ValueError(f"Expected a from-scratch Rev 2 player in {folder}")
    weights = check(folder / "model.safetensors", row["weights_sha256"])
    stamp = matches.digest(meta)
    if "schedule_positions" in row:
        parent = folder.parent / "model.json"
        if not parent.exists():
            parent = folder.parent / "progress.json"
        curve = matches.read(parent)["curve"][:len(row["shards"])]
        if not curve or curve[-1].get("snapshot_sha256") != stamp:
            raise ValueError(f"Snapshot differs from parent in {folder}")
        row["curve"] = curve
    if not row.get("curve"):
        raise ValueError(f"Missing training order for {folder}")
    return row, weights, stamp


def roster(arms, control):
    if not isinstance(arms, dict) or len(arms) < 2 or control not in arms:
        raise ValueError("Supply a control and at least one challenger")
    names = [name.lower() for name in arms]
    if (any(not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", name) or "-vs-" in name for name in names)
            or set(names) & RIVALS.keys() or len(set(names)) != len(names)):
        raise ValueError("Invalid or reserved arm name")
    players, stamps, reference = {}, {}, {}
    for name in [control, *sorted(arms.keys() - {control})]:
        paths = arms[name]
        if not isinstance(paths, (dict, list)) or len(paths) != 2:
            raise ValueError(f"Expected two seed directories for {name}")
        players[name], stamps[name] = {}, {}
        recipe, seen = None, set()
        entries = paths.items() if isinstance(paths, dict) else ((None, p) for p in paths)
        for label, path in entries:
            if not isinstance(path, str) or not path:
                raise ValueError(f"Invalid model directory for {name}")
            row, weights, stamp = model(path)
            seed = row["seed"]
            if seed in players[name] or label is not None and label != str(seed):
                raise ValueError(f"Repeated or mislabeled seed for {name}")
            if row["weights_sha256"] in seen:
                raise ValueError(f"Repeated weights across seeds for {name}")
            seen.add(row["weights_sha256"])
            fields = {k: row.get(k) for k in RECIPE}
            if recipe is not None and recipe != fields:
                raise ValueError(f"Different recipes within {name}")
            recipe = fields
            if name == control:
                reference[seed] = row
            if seed not in reference:
                raise ValueError(f"Unmatched seed for {name}")
            check_match(row, reference[seed])
            for key in ("schedule_positions", "schedule_steps"):
                if row.get(key) != reference[seed].get(key):
                    raise ValueError("Unmatched decay horizon")
            players[name][seed] = weights
            stamps[name][str(seed)] = stamp
    return players, stamps, sorted(reference)


def plan(names, control, stage, extra, stockfish):
    stages = {}
    if stage in ("all", "primary"):
        pairs = [(name, control) for name in names if name != control]
        for a, b in extra:
            if a not in names or b not in names or a == b or (a, b) in pairs or (b, a) in pairs:
                raise ValueError(f"Unknown or duplicate pairing {a} vs {b}")
            pairs.append((a, b))
        stages["primary"] = pairs
    elif extra:
        raise ValueError("--pair requires primary matches")
    if stage in ("all", "rivals"):
        stages["rivals"] = [(a, b) for b in ("pawn", "l1") for a in names]
    if stage == "pawn":
        stages["pawn"] = [(a, "pawn") for a in names]
    if stage == "stockfish" or stockfish:
        stages["stockfish"] = [(a, "stockfish64") for a in names]
    return stages


def opening_book(work, name):
    if name == "extra":
        root = work / "v63/extra"
        report = matches.read(check(root / "verification.json", EXTRA_AUDIT))
        check(root / "manifest.json", report["manifest"])
        n = report["replayed"]
        if (report["overlaps"] or report["engine_flips"] or report["training_rows"] != 10_000_000
                or report["repeated_engine_scores"] != 2 * n or report["unique_prefix_branch_root"] != 3 * n):
            raise ValueError("Unexpected expanded development book audit")
        path, sha, groups = root / "book.json", report["book"], n
    else:
        root = work / "v63/openings"
        book = matches.read(check(root / "manifest.json", OPENINGS))["books"][name]
        path, sha, groups = root / (name + ".json"), book["sha256"], book["families"]
        n = len(book["categories"])
    families = [key_at(line, 4) for line in matches.book(check(path, sha))]
    if len(set(families)) != groups or len(families) != n:
        raise ValueError("Development opening families changed")
    return path, sha, families


def play_stage(out, pairs, players, request, openings, families, rivals, guard):
    seeds, control = request["seeds"], request["control"]
    scores, baseline = {}, {}
    for a, b in pairs:
        key = f"{a}-vs-{b}"
        paths = []
        for seed in seeds:
            guard()
            path = out / key / str(seed)
            print(key, seed, flush=True)
            if b == "stockfish64":
                result = matches.stockfish(players[a][seed], rivals[b], openings, path, nodes=64, check=guard)
            else:
                other = rivals[b] if b in rivals else players[b][seed]
                result = matches.run(players[a][seed], other, openings, path)
            for seat, arm in (("candidate", a), ("opponent", b)):
                if arm in players and result[seat]["metadata_sha256"] != request["models"][arm][str(seed)]:
                    raise ValueError(f"Model changed after validation for {arm}")
            paths.append(path)
        guard()
        report = matches.aggregate(paths, openings, out / key / "pooled", group_plies=4)
        raw = opening_scores(paths, report)
        score = dict(bounds=report["observed_score_bounds"], grouped=report["grouped"],
                     by_seed=raw.mean(1).tolist(), games=report["games"], incomplete=report["incomplete"],
                     grouped_by_seed=[matches.grouped_interval(s, families) for s in raw])
        if b in rivals:
            if a == control:
                baseline[b] = raw
            else:
                gain = paired_gain(raw, baseline[b], families)
                gain["grouped_by_seed"] = [matches.grouped_interval(s, families)
                                           for s in raw - baseline[b][..., ::-1]]
                score["gain_vs_control"] = gain
        scores[key] = score
        print(key, score, flush=True)
    return dict(seeds=seeds, control=control, book=request["book"], group_plies=4, scores=scores)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("work", "arms", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--control", required=True)
    p.add_argument("--stage", choices=("primary", "rivals", "pawn", "stockfish", "all"), default="all")
    p.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"))
    p.add_argument("--stockfish", action="store_true", help="Add the 64-node Stockfish stage")
    p.add_argument("--book", choices=("screen", "extra", "final"), default="screen")
    p.add_argument("--dry-run", action="store_true", help="Check inputs and print match counts only")
    args = p.parse_args(argv)
    mx.set_default_device(mx.cpu)
    work, out = args.work.resolve(), args.out.resolve()
    stops = [work / version / "control/STOP" for version in ("v27", "v61", "v62", "v63")]

    def guard():
        if any(f.exists() for f in (*stops, work / "v61/STOP", out / "STOP")):
            raise InterruptedError("League stopped")

    guard()
    players, stamps, seeds = roster(matches.read(args.arms), args.control)
    stages = plan(players, args.control, args.stage, args.pair, args.stockfish)
    openings, stamp, families = opening_book(work, args.book)
    requested = {b for pairs in stages.values() for _, b in pairs}
    rivals = {b: check(work / path, sha) for b, (path, sha) in RIVALS.items() if b in requested}
    request = dict(book=args.book, openings_sha256=stamp, control=args.control,
                   seeds=seeds, models=stamps)
    if (out / "request.json").exists() and matches.read(out / "request.json") != request:
        raise ValueError("Different existing league inputs")
    for stage, pairs in stages.items():
        old = out / (stage + ".json")
        if old.exists() and set(matches.read(old)["scores"]) != {f"{a}-vs-{b}" for a, b in pairs}:
            raise ValueError(f"Use the original pairings or a fresh output directory for {stage}")
        print(args.book, stage, len(pairs) * len(seeds) * len(families) * 2, "games", flush=True)
    if args.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)
    matches.save(out / "request.json", request)
    for stage, pairs in stages.items():
        result = play_stage(out, pairs, players, request, openings, families, rivals, guard)
        matches.save(out / (stage + ".json"), result)


if __name__ == "__main__":
    main()
