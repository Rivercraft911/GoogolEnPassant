"""Compare the two earlier dense teachers at equal mix on public L1-long misses."""

import argparse
from pathlib import Path

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as dev, v64_endpoints
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_panels as panels, v64_targets as targets
from benchmarks.reporting.v64_endpoints import RESULTS


TRANSFER = "ba1f72172e133dce9311a5b761d988d08b0c73c7ed3c89a4de1ab2e679cd172f"
RIVALS = "f7eec49480d9c3907b38fb55378677886657ed4074da8cbd2893f5d36ef14223"
SEEDS = (6341, 6342)
ARMS = {"bt4": "candidate", "l1_student": "reference"}


def cached(folder, identity, checks):
    values = {}
    for k in ("puzzles", "endgames"):
        entry = read(folder/dev.stamp(identity)/(k+".json"))
        row = entry["record"]
        if (row["identity"] != identity or row["panel"] != k or dev.stamp(row) != checks[k]
                or entry["sha256"] != checks[k]):
            raise ValueError("Mismatched panel cases or player")
        values.update(row["cases"])
    return values


def run(work):
    v64_endpoints.guard(work)
    transfer = read(check(RESULTS/"v63-transfer.json", TRANSFER))
    original = read(check(RESULTS/"v64-targets.json", RIVALS))
    old = work/"v63"
    ref = read(check(old/"dev-results/blunder-teacher/report.json", transfer["panels"]["receipt"]))
    protocol = panels.cpu_protocol()
    if (original["protocol"] != protocol or not protocol.items() <= ref["protocol"].items()
            or transfer["role"] != "development" or transfer["seeds"] != list(SEEDS)):
        raise ValueError("Different protocol, selection or seeds")
    cases = {}
    for arm, name in ARMS.items():
        for row, fit in zip(ref["players"][name], transfer["players"][arm]["fits"], strict=True):
            identity = {k: row[k] for k in ("protocol", "metadata", "weights")}
            if (row["protocol"] != dev.stamp(ref["protocol"]) or row["params"] != 469142
                    or row["positions"] != 5_000_000 or row["blend"] != .8
                    or row["weights"] != fit["weights"] or row["seed"] != fit["seed"]):
                raise ValueError("Different Blunder or teaching recipe")
            checks = {k: row[k]["sha256"] for k in ("puzzles", "endgames")}
            cases[row["seed"], arm] = cached(old/"dev-cache", identity, checks)
    for name in ("l1", "pawn"):
        record = original["fits"][name]
        identity = dict(weights=record["weights"], name=name, protocol=dev.stamp(protocol))
        cases[name] = cached(work/"v64/scale-eval/rival-panels", identity, record["checks"])
    outcomes = {}
    for key in ("puzzles", "wins", "draws"):
        values = {k: v[key] for k, v in cases.items()}
        out = targets.subsets(values, panels.COUNTS[key], seeds=SEEDS, arms=tuple(ARMS), labels=tuple(ARMS))
        if out["all"]["paired"] != transfer["panels"]["paired"][key]:
            raise ValueError("Did not reproduce the teacher comparison")
        outcomes[key] = out
    return dict(role="development", seeds=list(SEEDS), positions=5_000_000, params=469142, transfer=TRANSFER,
                rivals=RIVALS, protocol=protocol, outcomes=outcomes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    work = p.parse_args().work.resolve()
    dest = work/"v64/scale-eval/dense.json"
    save(dest, run(work))
    print(dest, digest(dest))


if __name__ == "__main__":
    main()
