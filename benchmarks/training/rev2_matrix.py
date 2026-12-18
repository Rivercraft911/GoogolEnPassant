"""Write matched 5M and 10M development plans. The planner never starts a job."""

import argparse
from pathlib import Path

from benchmarks.evaluation.rev2_matches import save
from benchmarks.models.rev2 import SPRINT
from benchmarks.training.rev2 import teacher_share


SEEDS = {("blunder", 5): (6351, 6352), ("blunder", 10): (6361, 6362), ("book", 10): (6371, 6372)}
GROUPS = dict(architecture=SPRINT, targets=("echo", "pure", "constant", "fade"),
              regret=("echo", "regret", "regret_shuffled"))
GROUPS["sweep"] = (*SPRINT, "pure", "constant", "fade")
GROUPS["broad"] = (*GROUPS["sweep"], "regret", "regret_shuffled")


def plan(arms, teacher, size, millions):
    seeds = SEEDS[size, millions]
    if teacher not in ("l1", "bt4") or len(arms) != len(set(arms)) or not arms:
        raise ValueError("Expected a fixed teacher and unique arms")
    n = millions * 1_000_000
    step = 500_000
    average = sum(teacher_share(.8, "fade", i, step, n) for i in range(0, n, step)) * step / n
    shares = {"pure": 1., "archive": 0., "constant": round(average, 12)}
    marks = [1_000_000, 3_000_000 if millions == 5 else 5_000_000]
    jobs = {}
    for name in arms:
        if name not in (*GROUPS["broad"], "archive"):
            raise ValueError(f"Unknown treatment {name}")
        for seed in seeds:
            jobs[f"{name}-{seed}"] = dict(size=size, variant=name if name in SPRINT else "echo", seed=seed,
                teacher="archive" if name == "archive" else teacher, blend=shares.get(name, .8),
                method="fade" if name == "fade" else "raw", auxiliary=name if name.startswith("regret") else "none",
                positions=n, snapshots=marks)
    return jobs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=("blunder", "book"), default="blunder")
    p.add_argument("--millions", choices=(5, 10), type=int, default=5)
    p.add_argument("--teacher", choices=("l1", "bt4"), required=True)
    p.add_argument("--out", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--group", choices=tuple(GROUPS))
    group.add_argument("--arms", nargs="+")
    args = p.parse_args(argv)
    if (args.size, args.millions) not in SEEDS:
        p.error("The 5M development matrix is for Blunder")
    jobs = plan(GROUPS[args.group] if args.group else args.arms, args.teacher, args.size, args.millions)
    save(args.out, jobs)
    print(len(jobs), "fits", sum(j["positions"] for j in jobs.values()), "positions")


if __name__ == "__main__":
    main()
