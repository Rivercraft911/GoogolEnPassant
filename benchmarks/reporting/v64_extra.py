"""Check the Book data comparison on the earlier 320-family development book."""

import argparse
from pathlib import Path

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_endpoints as dev
from benchmarks.evaluation.rev2_league import opening_book
from benchmarks.evaluation.rev2_matches import book, digest, read, save
from benchmarks.reporting import v64_endpoints as study
from benchmarks.reporting.v64_suites import SEED


def verify_book(lines, families, original):
    if (len(lines) != 320 or any(len(line) != 14 for line in lines) or len(families) != 320
            or len(set(families)) != 320 or len(original) != 96 or set(original) & set(families)):
        raise ValueError("Expected 320 disjoint four-ply families")


def cohort(work, through):
    """Bind further development matches to the players in the main report."""
    if through not in (30, 60):
        raise ValueError("Expected 30M or 60M")
    marks = [10, 30] + ([60] if through == 60 else [])
    main = work/f"v64/scale-eval/book-{SEED}-{through}m.json"
    original = read(main)
    players = [dev.finished(work, work/f"v64/scale/book-{SEED}-{m}m") for m in marks]
    fits = dev.cohort(players[-1], players[:-1])
    _, initial_sha, initial = opening_book(work, "final")
    pool = read(check(study.RESULTS/"v63-scale-holdout.json", dev.SELECTION))
    if (original["games"]["openings"] != initial_sha or original["selection"] != dev.SELECTION
            or original["millions"] != through or original["role"] != "development" or original["seed"] != SEED
            or any(not fit.identity().items() <= original["fits"][str(m)].items() for m, fit in fits.items())):
        raise ValueError("Unmatched first panel, weights or training exclusions")
    return fits, dict(main=digest(main), selection=dev.SELECTION), pool["excluded"], initial


def run(work, through):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work/"v64/extra-eval"

    def stop():
        dev.guard(work)
        if (root/"STOP").exists():
            raise SystemExit("Stop requested")

    stop()
    fits, sources, excluded, initial = cohort(work, through)
    path, sha, families = opening_book(work, "extra")
    verify_book(book(check(path, sha)), families, initial)
    if excluded["v63/extra/book.json"] != sha:
        raise ValueError("Mismatched training exclusions")
    report = study.matchups(work, root, fits, path, sha, families, stop)
    if report["attempted"] != (3*len(fits)-1)*640 or report["families"] != 320:
        raise ValueError("Different pairings or family count")
    if through == 60:
        past = root/f"book-{SEED}-extra-30m.json"
        earlier = read(check(past, digest(study.RESULTS/"v64-extra-30m.json")))
        if (earlier["games"]["openings"] != sha
                or any(report["scores"][m] != earlier["games"]["scores"][m] for m in ("10", "30"))):
            raise ValueError("Previous expanded scores changed")
        sources["earlier"] = digest(past)
    stop()
    return dict(role="development", through=through, seed=SEED, params=982_214, sources=sources,
                fits={str(m): f.identity() for m, f in fits.items()}, games=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--through", type=int, choices=(30, 60), required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    report = run(work, args.through)
    dest = work/f"v64/extra-eval/book-{SEED}-extra-{args.through}m.json"
    save(dest, report)
    print(dest, digest(dest))


if __name__ == "__main__":
    main()
