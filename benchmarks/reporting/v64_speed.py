"""Aggregate local timings without mixing per-operation speed and total time saved."""

import argparse
from pathlib import Path
from statistics import median

from benchmarks.evaluation.rev2_matches import digest, read, save


def estimate(teacher, training, labels, visits):
    """Compute-only seconds under fixed rates. Label and train jobs run serially."""
    if min(teacher, training, labels, visits) <= 0:
        raise ValueError("Positive throughput and position counts required")
    return labels/teacher + visits/training


def summary(data):
    lab, step, game, full = [data[k] for k in ("labels", "updates", "games", "block")]
    if (lab["source"] != step["source"] or lab["source"] != full["file"]
            or lab["hardware"] != step["hardware"] or lab["hardware"] != full["hardware"]
            or full["teacher"] != lab["teacher"] or lab["teacher"] != game["reference"]
            or len({r["mlx"] for r in (lab, step, game, full)}) != 1
            or lab["rows"] != step["rows"] or step["rows"] != 8192
            or len(lab["rounds"]) != 3 or len(step["rounds"]) != 3
            or full["rows"] != 500_000 or full["batch"] != 64):
        raise ValueError("Incompatible benchmark series")
    if not all(r["reference"]["exact"] for r in lab["rounds"]):
        raise ValueError("Changed reference labels")
    def each(name):
        rows = [r[name] for r in lab["rounds"]]
        return dict(**lab["summary"][name], exact=all(row["exact"] for row in rows),
                    max_error=max(row["max_abs"] for row in rows), flips=sum(row["flips"] for row in rows))
    labels = {k: each(k) for k in lab["summary"]}
    updates = {k: dict(**v, weight_relative_l2=step["relative_weight_errors"][k])
               for k, v in step["summary"].items()}
    trials = game["trials"]
    if (game["games"] != 192 or len(trials) != 6
            or any(t["reference"]["plies"] != t["fast"]["plies"] for t in trials)
            or sum(t["reference"]["plies"] for t in trials) != game["plies"]):
        raise ValueError("Unpaired matches")
    def paired(key):
        return median(t["reference"][key] / t["fast"][key] for t in trials)
    games = dict(seed=game["seed"], games=game["games"], plies=game["plies"],
                 reference_seconds=sum(t["reference"]["seconds"] for t in trials),
                 fast_seconds=sum(t["fast"]["seconds"] for t in trials),
                 gain=paired("seconds"), policy_gain=paired("policy_s"), other_gain=paired("other_s"),
                 faster=sum(t["speedup"] > 1 for t in trials),
                 paired_ratios=[t["speedup"] for t in trials])
    scenarios = {}
    for label, student in (("reference", "reference"), ("fused64", "reference"),
                           ("reference", "both"), ("fused64", "both")):
        scenarios[f"{label}-{student}"] = estimate(
            labels[label]["rate"], updates[student]["rate"], 60_000_000, 70_000_000)
    return dict(mlx=lab["mlx"], hardware=lab["hardware"], trial_rows=lab["rows"],
                labels=labels, label_block=full, updates=updates, games=games,
                hypothetical_seconds=scenarios)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = args.work/"v64/speed"
    paths = {k: root/f"{k}.json" for k in ("labels", "updates", "games", "block")}
    data = {k: read(v) for k, v in paths.items()}
    report = summary(data)
    report["sources"] = {k: digest(v) for k, v in paths.items()}
    save(args.out, report)
    print(args.out, digest(args.out), report["hypothetical_seconds"])


if __name__ == "__main__":
    main()
