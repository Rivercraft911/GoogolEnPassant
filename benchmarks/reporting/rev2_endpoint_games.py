"""Compare finished schedules with two fixed opponents on the same development openings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as matches
from benchmarks.evaluation.rev2_league import RIVALS, opening_book
from benchmarks.reporting.rev2_endpoints import RESULTS, SEEDS, roster
from benchmarks.training.rev2_study import opening_scores


def guard(work):
    stops = [work / f"v{v}/control/STOP" for v in (27, 61, 62, 63)]
    if any(p.exists() for p in [*stops, work/"v61/STOP", work/"v63/size/STOP"]):
        raise SystemExit("Stop requested")


def location(work, root, name, mark, seed, rival, contract):
    """Read existing games in place. Only missing pairings get new directories."""
    v = work / "v63"
    if mark == 10 and seed >= 6361:
        return v / f"league/short-{name}-final/echo-vs-{rival}/{seed}"
    if rival == "pawn":
        if mark == 10:
            return v / f"size/matches/{name}-vs-pawn/10" / str(SEEDS[name][mark].index(seed))
        if seed == 6231:
            return v / "short" / contract / f"{name}-vs-pawn"
    return root / f"{name}-{mark}m-vs-{rival}" / str(seed)


def play(job):
    work, path, candidate, opponent, starts = job
    guard(work)
    print(path.parent.name, path.name, flush=True)
    matches.run(candidate, opponent, starts, path)


def paired_change(late, early, families):
    """Pair openings, allowing different numbers of training seeds at each budget."""
    a, b = late.mean(0), early.mean(0)
    if a.shape != (len(families), 2) or b.shape != a.shape:
        raise ValueError("Unaligned opening families")
    change = a - b[:, ::-1]
    return dict(bounds=change.mean(0).tolist(), **matches.grouped_interval(change, families))


def run(work, workers):
    root = work / "v63/size/endpoint-games"
    root.mkdir(parents=True, exist_ok=True)
    players, _, sources = roster(work, lambda: guard(work))
    plan = matches.read(RESULTS / "v63-size-plan.json")
    starts, sha, families = opening_book(work, "final")
    if plan["openings"]["final"] != dict(sha256=sha, starts=len(families), families=len(set(families))):
        raise ValueError("Changed opening set")
    groups, jobs = {}, []
    for rival in ("l1", "pawn"):
        relative, stamp = RIVALS[rival]
        opponent = check(work / relative, stamp)
        for name, mark, path, _, seed in players:
            dest = location(work, root, name, mark, seed, rival, plan["contract"])
            groups.setdefault((name, rival, mark), []).append((dest, seed, matches.digest(path)))
            if not (dest / "summary.json").exists():
                if not dest.is_relative_to(root):
                    raise ValueError(f"Restore earlier development games in {dest}")
                jobs.append((work, dest, path, opponent, starts))
    print(len(jobs), "pairings to play", flush=True)
    if jobs:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(play, jobs))
    scores, arrays, changes = {}, {}, {}
    for (name, rival, mark), entries in groups.items():
        guard(work)
        key = f"{name}-vs-{rival}"
        paths = [path for path, _, _ in entries]
        info = matches.aggregate(paths, check(starts, sha), root / "pooled" / key / str(mark), group_plies=4)
        by_seed = []
        for (_, seed, weights), r in zip(entries, info["by_run"], strict=True):
            if (r["candidate"]["weights_sha256"] != weights or r["candidate"]["seed"] != seed
                    or r["opponent"]["weights_sha256"] != RIVALS[rival][1]
                    or r["games"] != 2*len(families) or r["cap"] != 320):
                raise ValueError("Unexpected player or match")
            by_seed.append(dict(seed=seed, weights=weights, receipt=r["summary_sha256"],
                                bounds=r["observed_score_bounds"]))
        rows = opening_scores(paths, info)
        np.testing.assert_allclose(rows.mean((0, 1)), info["observed_score_bounds"])
        arrays.setdefault(key, {})[mark] = rows
        scores.setdefault(key, {})[str(mark)] = dict(
            by_seed=by_seed, **{k: info[k] for k in ("games", "wins", "draws", "losses", "incomplete",
                                                     "observed_score_bounds", "grouped")})
        print(key, mark, info["observed_score_bounds"], flush=True)
    for key, marks in arrays.items():
        changes[key] = {f"{b}m-{a}m": paired_change(marks[b], marks[a], families)
                        for b in marks for a in marks if b > a}
    return dict(role="development", sources=sources, openings=sha, starts=len(families),
                families=len(set(families)), scores=scores, changes=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    matches.save(args.out, run(args.work.resolve(), args.workers))
