"""Locate changes in complete public puzzle solutions on the fixed size trajectories."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.training.rev2_short import SIZE_PLAN
from gep.evaluation import puzzles

REFERENCES = {
    "pawn": ("verified.npz", "Pawn", "bc490fee27b697c45a189f3ff0dc4429918b3addddf7aaa83d686947fb2e7415"),
    "l1": ("kil.npz", "solved", "5514b2cf17628389b3129e0b94662e98b6ba3ec3ca7c9ff6afa12f02e4631778"),
}


def masks(rows):
    n = np.array([len(row["Moves"].split()) for row in rows])
    if np.any(n % 2) or np.any(n < 2):
        raise ValueError("Expected pairs of moves")
    rating = np.array([int(row["Rating"]) for row in rows])
    return dict(all=n > 0, one=n == 2, two=n == 4, three=n == 6, longer=n >= 8,
                hard=rating >= 1600, expert=rating >= 2000)


def decisions(path, meta):
    doc = read(path)
    row = doc["record"]
    if (dev.stamp(row) != doc["sha256"] or row["panel"] != "puzzles" or meta["puzzles"]["sha256"] != doc["sha256"]
            or any(row["identity"][k] != meta[k] for k in ("weights", "protocol", "metadata"))):
        raise ValueError("Different puzzle panel")
    flags = np.asarray(row["cases"]["puzzles"])
    if (flags.dtype != np.bool_ or flags.shape != (10000,) or flags.sum() != meta["puzzles"]["solved"]
            or meta["puzzles"]["total"] != len(flags)):
        raise ValueError("Missing or inconsistent puzzle results")
    return flags


def progress(marks, group, refs):
    halfway, end = (marks[m][:, group] for m in ("5", "10"))
    out = dict(solved={m: data[:, group].sum(1).tolist() for m, data in marks.items()},
               gained=(end & ~halfway).sum(1).tolist(), lost=(halfway & ~end).sum(1).tolist(),
               change=paired(end, halfway), all_three=int(end.all(axis=0).sum()))
    for name, flags in refs.items():
        rival = flags[group]
        out[name] = dict(**paired(end, np.broadcast_to(rival, end.shape)), solved=int(rival.sum()),
                         student_only=int((end.all(0) & ~rival).sum()),
                         rival_only=int((rival & ~end.any(0)).sum()))
    return out


def run(work, source):
    root = work / "v63/size"
    plan = read(check(root / "plan.json", SIZE_PLAN))
    report = read(check(root / "panels.json", source))
    if report["plan"] != SIZE_PLAN:
        raise ValueError("Wrong size study")
    rows = puzzles.read_puzzles(check(work / dev.PUBLIC, dev.SOURCES[dev.PUBLIC]))
    rating = np.array([int(row["Rating"]) for row in rows])
    names = np.array([row["PuzzleId"] for row in rows])
    refs = {}
    for name, (file, key, stamp) in REFERENCES.items():
        with np.load(check(work / "v23/ref" / file, stamp), allow_pickle=False) as base:
            np.testing.assert_array_equal(base["rating"], rating)
            if name == "l1":
                np.testing.assert_array_equal(base["names"], names)
            refs[name] = base[key]
            if refs[name].dtype != np.bool_ or refs[name].shape != rating.shape:
                raise ValueError("Incomplete reference")
    sets = masks(rows)
    expected = dict(pawn=[7464, 1812, 569], l1=[8085, 2225, 774])
    for name, flags in refs.items():
        if [int(flags[sets[k]].sum()) for k in ("all", "hard", "expert")] != expected[name]:
            raise ValueError("Reference differs from V23")
    results = {}
    for size in ("blunder", "book"):
        marks = {}
        for m in ("1", "5", "10"):
            reports = report["players"][size][m]
            flags = []
            for ref, meta in zip(plan["players"][size][m], reports, strict=True):
                if ref["weights"] != meta["weights"] or ref["seed"] != meta["seed"]:
                    raise ValueError("Checkpoint changed")
                identity = {k: meta[k] for k in ("protocol", "metadata", "weights")}
                flags.append(decisions(root / "panels" / dev.stamp(identity) / "puzzles.json", meta))
            marks[m] = np.stack(flags)
        results[size] = {k: progress(marks, subset, refs) for k, subset in sets.items()}
        print("Verified", size, flush=True)
    return dict(code=digest(Path(__file__)), plan=SIZE_PLAN, panels=source, puzzle_sha=dev.SOURCES[dev.PUBLIC],
                references={k: v[-1] for k, v in REFERENCES.items()}, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--panels-sha256", required=True)
    args = parser.parse_args()
    out = run(args.work, args.panels_sha256)
    save(args.work / "v63/size/difficulty.json", out)


if __name__ == "__main__":
    main()
