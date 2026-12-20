"""Compare matched Book decisions with the exact blended target and its two sources."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np

from benchmarks.evaluation import v64_quality as quality
from benchmarks.evaluation.rev2_matches import digest, save


DRAWS, BOOT = 20_000, 641145


def paired(delta):
    """Resample paired positions via counts at each discrete difference in WDL."""
    delta = np.asarray(delta)
    n = delta.size
    if (delta.shape != (n,) or not n or delta.dtype.kind != "i"
            or delta.min() < -2000 or delta.max() > 2000):
        raise ValueError("Need one signed difference in half-permille units per board")
    values, counts = np.unique(delta, return_counts=True)
    rng = np.random.default_rng(BOOT)
    estimates = np.empty(DRAWS)
    for i in range(0, DRAWS, 512):
        part = estimates[i:i+512]
        part[:] = (rng.multinomial(n, counts/n, size=len(part)) @ values)/(2000*n)
    return dict(n=n, better=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                change=float(delta.mean()/2000), ci95=np.quantile(estimates, [.025, .975]).tolist())


def groups(slots, grades):
    """Use only the source policies and the smaller node budget to form subsets."""
    gap = grades["archive"] - grades["l1"]
    retained = slots["blend"] == slots["l1"]
    groups = {}
    for side, sign in (("archive", 1), ("l1", -1)):
        first, second = (gap*sign >= 200).T
        for name, selected in (("kept", retained), ("changed", ~retained)):
            take = first & selected
            n = int(take.sum())
            active = {}
            if n:
                for k, col in slots.items():
                    change = grades[k][take, 1]-grades["l1"][take, 1]
                    active[k] = dict(l1=int((col[take] == slots["l1"][take]).sum()),
                                     archive=int((col[take] == slots["archive"][take]).sum()),
                                     change=float(change.mean()/2000))
            groups[f"{side}_{name}"] = dict(n=n, confirmed=int((take & second).sum()), players=active)
    return groups


def comparisons(slots, grades, material):
    n = len(material)
    if (set(slots) != set(grades) or not {"l1", "archive", "blend", "10"} <= set(grades)
            or any(v.shape != (n,) for v in slots.values())
            or any(v.shape != (n, 2) or v.dtype.kind != "i" or v.min() < 0 or v.max() > 2000
                   for v in grades.values())):
        raise ValueError("Incomplete panel of matched decisions")
    marks = sorted((s for s in slots if s.isdecimal()), key=int)
    pairs = [(k, "l1") for k in slots if k != "l1"] + [(k, "blend") for k in marks]
    pairs += [(b, a) for a, b in pairwise(marks)]
    pairs += [(k, "10") for k in marks if int(k) > 10 and (k, "10") not in pairs]
    results = {}
    for a, b in pairs:
        delta = grades[a] - grades[b]
        same = slots[a] == slots[b]
        if delta[same].any():
            raise ValueError("Identical moves have different evaluations")
        results[a+"-"+b] = dict(changed=int((~same).sum()), all=paired(delta[:, 1]),
                                shallow=paired(delta[:, 0]), late=paired(delta[material <= 12, 1]),
                                other=paired(delta[material > 12, 1]))
    return dict(results=results, disagreements=groups(slots, grades), draws=DRAWS, bootstrap=BOOT)


def run(work, through, execute=False):
    meta, slots, grades, pieces = quality.measure(work, through, execute)
    out = comparisons(slots, grades, pieces)
    quality.dev.guard(work)
    return dict(**meta, **out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--through", type=int, choices=quality.SCHEDULES, required=True)
    p.add_argument("--execute", action="store_true", help="Run a local judge for missing decisions")
    args = p.parse_args()
    work = args.work.resolve()
    report = run(work, args.through, args.execute)
    dest = work/f"v64/scale-eval/book-{quality.SEED}-quality-{args.through}m.json"
    save(dest, report)
    print(dest, digest(dest), report["results"][f"{args.through}-l1"]["all"])


if __name__ == "__main__":
    main()
