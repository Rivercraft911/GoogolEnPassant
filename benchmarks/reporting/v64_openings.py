"""Play Book at successive data budgets on three published V61 opening suites."""

import argparse
from pathlib import Path

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_sprint import SUITES as MANIFEST
from benchmarks.data.rev2_suites import LIMITS, NODES, eligible, key_at
from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_league import opening_book
from benchmarks.evaluation.rev2_matches import book, digest, read, save
from benchmarks.reporting import v64_endpoints as main_eval, v64_extra
from benchmarks.reporting.v64_suites import SEED, SUITES


FAMILIES = dict(realistic=63, balanced=48, chaotic=128)
SHARED = dict(realistic=18, balanced=12, chaotic=0)


def panels(work, excluded, initial):
    parent = work/"v61/suites"
    manifest = read(check(parent/"manifest.json", MANIFEST))
    if tuple(manifest["budgets"]) != tuple(NODES):
        raise ValueError("Changed engine limits")
    used, prior = set(), {}
    for label in ("final", "extra"):
        path, stamp, prior[label] = opening_book(work, label)
        used.update(key_at(line, len(line)) for line in book(check(path, stamp)))
    if prior["final"] != initial:
        raise ValueError("Different main opening families")
    policy = set(prior["extra"])
    result = {}
    for label in SUITES:
        row = manifest["suites"][label]
        path = parent/f"{label}.json"
        lines = book(check(path, row["sha256"]))
        details = read(check(parent/f"{label}-details.json", row["details"]))
        families = [key_at(line, 4) for line in lines]
        roots = {key_at(line, len(line)) for line in lines}
        if (row["sha256"] != excluded[str(path.relative_to(work))] or len(roots) != 128 or roots & used
                or [r["line"] for r in details] != lines or any(not eligible(r, label) for r in details)
                or row["limit_cp"] != LIMITS[label] or len(set(families)) != FAMILIES[label]
                or len(set(families) & set(initial)) != SHARED[label] or policy.intersection(families)):
            raise ValueError("Changed opening selections, exclusions, engine scores or overlaps")
        used.update(roots)
        result[label] = path, row["sha256"], families
    return result


def compare(row, label, count, prior):
    if (row["starts"] != 128 or row["families"] != FAMILIES[label]
            or row["attempted"] != (3*count-1)*256 or row["group_plies"] != 4
            or row["completed"] + row["incomplete"] != row["attempted"]):
        raise ValueError("Changed suite or game count")
    if prior is not None:
        old = prior["suites"][label]
        if (row["openings"] != old["openings"]
                or any(row["scores"][m] != old["scores"][m] for m in ("10", "30"))):
            raise ValueError("Previous suite scores changed")


def run(work, through):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work/"v64/opening-eval"

    def stop():
        dev.guard(work)
        if (root/"STOP").exists():
            raise SystemExit("Stop requested")

    stop()
    fits, sources, excluded, initial = v64_extra.cohort(work, through)
    sources["suites"] = MANIFEST
    prior = None
    if through == 60:
        past = root/f"book-{SEED}-openings-30m.json"
        prior = read(check(past, digest(main_eval.RESULTS/"v64-openings-30m.json")))
        sources["earlier"] = digest(past)
    results = {}
    for label, (path, sha, families) in panels(work, excluded, initial).items():
        stop()
        print(label, flush=True)
        games = main_eval.matchups(work, root/label, fits, path, sha, families, stop)
        compare(games, label, len(fits), prior)
        results[label] = games
    stop()
    return dict(role="development", seed=SEED, through=through, params=982_214, sources=sources,
                fits={str(m): f.identity() for m, f in fits.items()}, shared=SHARED, suites=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--through", type=int, choices=(30, 60), required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    report = run(work, args.through)
    out = work/f"v64/opening-eval/book-{SEED}-openings-{args.through}m.json"
    save(out, report)
    print(out, digest(out))


if __name__ == "__main__":
    main()
