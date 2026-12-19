"""Measure how the Book advantage changes over one schedule, using existing players only."""

import argparse
from pathlib import Path

import chess
import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as dev, rev2_matches as matches
from benchmarks.evaluation.rev2_league import RIVALS, opening_book
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_diagnostics, rev2_gate as gate
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.reporting.rev2_cost_checks import snapshots
from benchmarks.reporting.rev2_secondary import identities
from benchmarks.training.rev2_study import opening_scores

SIZES = ("book", "blunder")
MARKS = (1, 5, 10)
CONTRASTS = ((10, 1), (5, 1), (10, 5))
PAIRS = (("book", "blunder", "extra"), ("book", "pawn", "final"), ("blunder", "pawn", "final"))


def design(work, contract, pin, guard):
    """Require exact membership in both graded sets and a common sequence of training shards."""
    spec = gate.contract_data(contract, pin)
    roots, identities_by_size, grades, shared = {}, {}, {}, {}
    for size in SIZES:
        path = work / f"v63/confirmation/report-{size}/report.json"
        grade = read(path)
        grades[size] = digest(path)
        if not grade["passed"] or grade["uncertain"]:
            raise ValueError("Expected both sizes to pass the independent comparison")
        players = identities(spec, pin, grade, size)["candidate"]
        _, pairs, _ = rev2_diagnostics.verified(work, spec, size, None, guard)
        for mark in MARKS:
            selected, ids = [], []
            for player in players:
                guard()
                pair = pairs[player["seed"]]
                parent, meta = pair["candidate"]
                check(parent / "model.json", player["metadata_sha256"])
                check(parent / "model.safetensors", player["weights_sha256"])
                weight = snapshots(pair, mark)[0]
                record = read(weight.with_suffix(".json"))
                same = ("size", "seed", "params", "init", "variant", "blend", "passes")
                if (any(record[k] != meta[k] for k in same) or record["positions"] != mark * 1_000_000
                        or record["steps"] != mark * 1954 or record["variant"] != "echo" or record["blend"] != .8):
                    raise ValueError("Snapshot differs from the prescribed trajectory")
                if shared.setdefault(mark, record["shards"]) != record["shards"]:
                    raise ValueError("Different source positions")
                selected.append(check(weight, record["weights_sha256"]))
                ids.append(dict(seed=player["seed"], weights=record["weights_sha256"],
                                metadata=digest(weight.with_suffix(".json"))))
            roots[size, mark] = selected
            identities_by_size.setdefault(size, {})[str(mark)] = ids
    pawn, sha = RIVALS["pawn"]
    for mark in MARKS:
        roots["pawn", mark] = [check(work / pawn, sha)] * 3
    books = {name: opening_book(work, name) for name in ("extra", "final")}
    details = {name: dict(sha256=h, starts=len(f), families=len(set(f))) for name, (_, h, f) in books.items()}
    if [(x["starts"], x["families"]) for x in details.values()] != [(320, 320), (96, 50)]:
        raise ValueError("Changed development opening families")
    request = dict(contract=pin, grades=grades, players=identities_by_size, openings=details, pawn=sha,
                   cap=320, sources=dev.SOURCES, role="development", device="cpu", mlx=mx.__version__,
                   chess=chess.__version__, numpy=np.__version__, code=digest(Path(__file__)),
                   evaluator=digest(Path(dev.__file__)), arena=digest(Path(matches.__file__)))
    return request, roots, books


def spread(a, b):
    """Subtract lower minus upper and upper minus lower, including any uncompleted games."""
    if (a.shape != b.shape or a.ndim != 3 or a.shape[0] != 3 or a.shape[-1] != 2
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or (a[..., 0] > a[..., 1]).any() or (b[..., 0] > b[..., 1]).any()):
        raise ValueError("Expected aligned score bounds for three seed pairs")
    return a - b[..., ::-1]


def measure(values, families):
    if values.shape != (3, len(families), 2):
        raise ValueError("Unpaired openings")
    return dict(bounds=values.mean((0, 1)).tolist(), by_seed=values.mean(1).tolist(),
                grouped=matches.grouped_interval(values.mean(0), families))


def changes(series, families):
    return {f"{a}m-{b}m": measure(spread(series[a], series[b]), families) for a, b in CONTRASTS}


def combine(folders, runs, sha, families):
    """Join by the three preselected slots. The two sizes use different seed numbers."""
    if len(runs) != 3 or len(folders) != 3 or any(
            r["openings_sha256"] != sha or r["games"] != 2 * len(families) for r in runs):
        raise ValueError("Incomplete or different openings")
    rows = opening_scores(folders, dict(by_run=runs))
    item = measure(rows, families)
    counts = {k: sum(r[k] for r in runs) for k in ("games", "wins", "draws", "losses", "incomplete")}
    if counts["games"] != sum(counts[k] for k in ("wins", "draws", "losses", "incomplete")):
        raise ValueError("Inconsistent game counts")
    score = (counts["wins"] + .5 * counts["draws"]) / counts["games"]
    np.testing.assert_allclose(item["bounds"], [score, score + counts["incomplete"] / counts["games"]],
                               rtol=0, atol=1e-10)
    return dict(**item, **counts, receipts=[digest(p/"summary.json") for p in folders]), rows


def games(root, players, books, guard):
    scores, values, gains = {}, {}, {}
    for a, b, name in PAIRS:
        path, sha, families = books[name]
        key = f"{a}-vs-{b}"
        stats, rows = {}, {}
        for mark in MARKS:
            out = root / "matches" / key / str(mark)
            folders = [out / str(i) for i in range(3)]
            runs = []
            for folder, first, second in zip(folders, players[a, mark], players[b, mark], strict=True):
                guard()
                runs.append(matches.run(first, second, check(path, sha), folder))
            stats[str(mark)], rows[mark] = combine(folders, runs, sha, families)
            print(key, mark, stats[str(mark)]["bounds"], flush=True)
        scores[key] = stats
        values[key] = rows
        gains[key] = changes(rows, families)
    common = books["final"][2]
    difference = {m: spread(values["book-vs-pawn"][m], values["blunder-vs-pawn"][m]) for m in MARKS}
    return dict(scores=scores, growth=gains, pawn_gap={str(m): measure(d, common) for m, d in difference.items()},
                pawn_gap_change=changes(difference, common))


def panels(work, root, players, guard):
    tests = dev.panels(work)
    protocol = dict(sources=dev.SOURCES, evaluator=digest(Path(dev.__file__)), device="cpu",
                    mlx=mx.__version__, numpy=np.__version__, chess=chess.__version__)
    results, by_mark, cases = {}, {}, {}
    for mark in MARKS:
        for size in SIZES:
            items, values = [], []
            for weight in players[size, mark]:
                guard()
                record, outcome = dev.score(weight.parent, read(weight.with_suffix(".json")),
                                            tests, root / "panels", protocol)
                items.append(record)
                values.append(outcome)
            results.setdefault(size, {})[str(mark)] = items
            cases[size, mark] = {key: np.array([v[key] for v in values], dtype=float) for key in values[0]}
        by_mark[str(mark)] = {k: paired(cases["book", mark][k], cases["blunder", mark][k])
                              for k in cases["book", mark]}
    difference = {}
    for k in cases["book", 1]:
        gain = [cases[size, 10][k] - cases[size, 1][k] for size in SIZES]
        difference[k] = paired(*gain)
    return dict(players=results, comparisons=by_mark, growth_10m_minus_1m=difference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "games", "panels"))
    for name in ("work", "contract"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--plan-sha256")
    args = parser.parse_args()
    if bool(args.plan_sha256) == (args.stage == "plan"):
        parser.error("Only games and panels require the original plan digest")
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    work = args.work.resolve()
    root = work / "v63/size"
    root.mkdir(exist_ok=True)

    def guard():
        if any(p.exists() for p in (root/"STOP", work/"v63/control/STOP", work/"v27/control/STOP")):
            raise SystemExit("Stop requested")

    guard()
    plan, players, books = design(work, args.contract, args.contract_sha256, guard)
    source = root / "plan.json"
    if args.stage == "plan":
        save(source, plan)
        print("Plan", digest(source))
        return
    if read(check(source, args.plan_sha256)) != plan:
        raise ValueError("Different model, evaluation settings or openings")
    result = (games(root, players, books, guard) if args.stage == "games"
              else panels(work, root, players, guard))
    guard()
    check(source, args.plan_sha256)
    out = root / (args.stage + ".json")
    save(out, dict(plan=args.plan_sha256, **result))
    print(out.name, digest(out))


if __name__ == "__main__":
    main()
