"""Re-use three existing matched 10M Book pairs to measure the impact of L1 targets."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as dev, v64_endpoints
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_panels as panels, v64_recovery as recovery
from benchmarks.reporting.rev2_comparison import check_match, paired
from benchmarks.reporting.v64_endpoints import RESULTS


SEEDS = (6221, 6222, 6223)
GRADE = "db911b298ba219d55f16208e448e9fa9b0ddf2c8c4e8176d24152a10b9e24c1c"
CASES = "de61b49fee1d30e72ede13458e2d4a20113e32817e4acb11538fca41c9f072a9"
ARMS = {"candidate": .8, "archive": 0.}


def inputs(base):
    grade = read(check(base/"confirmation/report-book/report.json", GRADE))
    pins = {(r["seed"], r["arm"]): r for r in grade["inputs"]}
    if (grade["backend"]["gpu"] != "B200" or len(pins) != len(grade["inputs"])
            or set(pins) != {(s, arm) for s in SEEDS for arm in ARMS}):
        raise ValueError("Unexpected historical experiment")
    models = {}
    for (seed, arm), pin in pins.items():
        folder = base/"book-recovery/models"/f"book-{arm}-{seed}"
        spec = read(check(folder/"model.json", pin["metadata"]))
        check(folder/"model.safetensors", pin["weights"])
        if (spec["weights_sha256"] != pin["weights"] or spec["seed"] != seed or spec["size"] != "book"
                or spec["params"] != 982214 or spec["passes"] != 2 or spec["variant"] != "echo"
                or spec["positions"] != 10_000_000 or spec["blend"] != ARMS[arm]):
            raise ValueError("Different weights or recipe")
        models[seed, arm] = (folder, spec)
    for seed in SEEDS:
        check_match(*(models[seed, arm][1] for arm in ARMS))
    return models


def subsets(cases, n, *, seeds=SEEDS, arms=tuple(ARMS), labels=("blend", "archive")):
    """Each paired observation is a case, with training-seed variation reported separately."""
    l1, pawn = (recovery.binary(cases[name], n) for name in ("l1", "pawn"))
    measurements = [np.stack([recovery.binary(cases[s, arm], n) for s in seeds]) for arm in arms]
    left, right = labels
    out = {}
    for name, mask in (("all", np.ones(n, bool)), ("l1_missed", ~l1),
                       ("l1_solved", l1), ("both_missed", ~l1 & ~pawn)):
        a, b = (flags[:, mask] for flags in measurements)
        counts = {"n": int(mask.sum()), left: a.sum(1).tolist(), right: b.sum(1).tolist(),
                  left+"_only": (a & ~b).sum(1).tolist(), right+"_only": (b & ~a).sum(1).tolist()}
        if mask.sum() >= 25:
            counts["paired"] = paired(a, b)
        out[name] = counts
    return out


def run(work):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    v64_endpoints.guard(work)
    root = work/"v64/scale-eval"
    old = work/"v63"
    models = inputs(old)
    prior = read(check(RESULTS/"v63-size-panels.json", CASES))
    published = {r["seed"]: r for r in prior["players"]["book"]["10"]}
    tests = dev.panels(work)
    checks = {k: tests[k] for k in ("puzzles", "endgames")}
    protocol = panels.cpu_protocol()
    receipts, flags = {}, {}
    for key, (folder, spec) in models.items():
        v64_endpoints.guard(work)
        seed, arm = key
        cache = root/"target-panels"
        if arm == "candidate":
            cache = old/"size/panels"
            identity = dict(protocol=dev.stamp(protocol), metadata=dev.stamp(spec), weights=spec["weights_sha256"])
            if any(not (cache/dev.stamp(identity)/(k+".json")).exists() for k in checks):
                raise ValueError("Missing historical cases")
        raw, flags[key] = dev.score(folder, spec, checks, cache, protocol)
        if arm == "candidate" and any(raw[k] != published[seed][k] for k in checks):
            raise ValueError("Different published candidate results")
        receipts[f"{arm}-{seed}"] = dict(metadata=digest(folder/"model.json"), weights=spec["weights_sha256"],
                                         checks={k: raw[k]["sha256"] for k in checks})
    original = read(root/"book-6411-recovery-10m.json")
    for name in ("l1", "pawn"):
        receipt, flags[name] = recovery.opponent(name, work, root/"rival-panels", checks, protocol)
        if original["protocol"] != protocol or receipt != original["fits"][name]:
            raise ValueError("Wrong rival panel")
        receipts[name] = receipt
    outcomes = {k: subsets({p: v[k] for p, v in flags.items()}, panels.COUNTS[k])
                for k in ("puzzles", "wins", "draws")}
    v64_endpoints.guard(work)
    return dict(role="development", seeds=list(SEEDS), positions=10_000_000, params=982214, grade=GRADE,
                cases=CASES, protocol=protocol, fits=receipts, outcomes=outcomes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    work = p.parse_args().work.resolve()
    table = run(work)
    dest = work/"v64/scale-eval/targets.json"
    save(dest, table)
    print(dest, digest(dest))


if __name__ == "__main__":
    main()
