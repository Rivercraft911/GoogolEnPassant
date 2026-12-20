"""Does Book's lead over Blunder grow with fresh data on the same Mac?"""

import argparse
from itertools import combinations
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as panels, rev2_matches as matches, v64_endpoints as dev
from benchmarks.evaluation.rev2_league import RIVALS, opening_book
from benchmarks.reporting import v64_extra as extra, v64_panels as checks
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.reporting.rev2_endpoint_games import paired_change
from benchmarks.reporting.v64_endpoints import RESULTS
from benchmarks.training import v64_blunder as small


MARKS = (10, 30, 60)
SIZES = ("book", "blunder")
RIVALS_USED = ("l1", "pawn")


def differences(series):
    for early, late in combinations(MARKS, 2):
        yield f"{late}m-{early}m", series[late], series[early]


def paired_games(series, families):
    """Subtract within openings, including opposite endpoints for each censored score."""
    values, gaps = {}, {}
    keys = {"direct", *((n, r) for n in SIZES for r in RIVALS_USED)}
    for mark in MARKS:
        rows = series[mark]
        if (set(rows) != keys or any(a.shape != (1, len(families), 2) or not np.isfinite(a).all()
                                    or np.any(a < 0) or np.any(a > 1) or np.any(a[..., 0] > a[..., 1])
                                    for a in rows.values())):
            raise ValueError("Expected one aligned interval per opening and pairing")
        values[mark] = dict(direct=rows["direct"])
        gaps[str(mark)] = {}
        for rival in RIVALS_USED:
            book, blunder = (rows[n, rival] for n in SIZES)
            gaps[str(mark)][rival] = paired_change(book, blunder, families)
            values[mark][rival] = book - blunder[..., ::-1]
    changes = {key: {k: paired_change(late[k], early[k], families) for k in late}
               for key, late, early in differences(values)}
    return gaps, changes


def games(work, pairs, suite, original, stop):
    starts, sha, families = opening_book(work, suite)
    prior = original["games"]
    if ((sha, len(families), len(set(families))) != (prior["openings"], prior["starts"], prior["families"])
            or any(not row[0].identity().items() <= original["fits"][str(m)].items() for m, row in pairs.items())):
        raise ValueError("Different reference players or opening families")
    folder = "extra-eval" if suite == "extra" else "scale-eval"
    earlier = work/"v64"/folder/"matches"/str(small.SEED)
    root = work/"v64/size"/str(small.SEED)/suite
    results, arrays = {}, {}

    def assess(path, first, second, identity, play=True):
        stop()
        print(suite, path.name, flush=True)
        if play:
            dev.play(first.weights, second, starts, path, stop)
        return dev.verify(path, check(starts, sha), path/"pooled", first, identity, families, stop)

    for m, (book, blunder) in pairs.items():
        scores, arr = dict(book={}, blunder={}), {}
        scores["direct"], arr["direct"] = assess(root/f"{m}m-book-vs-blunder", book, blunder.weights, blunder)
        for r in RIVALS_USED:
            path, stamp = RIVALS[r]
            weights = check(work/path, stamp)
            row, arr["book", r] = assess(earlier/f"{m}m-vs-{r}", book, weights, stamp, play=False)
            if row != prior["scores"][str(m)][r]:
                raise ValueError("Existing Book match report changed")
            scores["book"][r] = row
            scores["blunder"][r], arr["blunder", r] = assess(root/f"{m}m-blunder-vs-{r}", blunder, weights, stamp)
        arrays[m], results[str(m)] = arr, scores
    gaps, changes = paired_games(arrays, families)
    return dict(openings=sha, starts=len(families), families=len(set(families)), group_plies=4, cap=dev.CAP,
                bootstrap_seed=matches.SEED, bootstrap_replicates=matches.DRAWS,
                scores=results, gaps=gaps, changes=changes)


def case_changes(cases):
    """Always Book minus Blunder. Lower is better for loss and KL."""
    gap_rows, gaps = {}, {}
    for m in MARKS:
        a, b = cases[m]
        if set(a) != set(b) or not a:
            raise ValueError("Mismatched panels")
        gaps[str(m)] = {k: paired([a[k]], [b[k]]) for k in a}
        gap_rows[m] = {k: np.subtract(a[k], b[k], dtype=np.float64) for k in a}
    changes = {key: {k: paired([late[k]], [early[k]]) for k in late}
               for key, late, early in differences(gap_rows)}
    return gaps, changes


def measure(work, pairs, main, original, stop):
    root = work/"v64/scale-eval"
    fits = {f"{n}-{m}": f for m, pair in pairs.items() for n, f in zip(SIZES, pair, strict=True)}
    kl = {}
    sample, losses = dev.losses(work, root, fits, stop, by_board=kl)
    protocol = checks.cpu_protocol()
    if original["protocol"] != protocol or main["panel"] != sample:
        raise ValueError("Changed panel protocol")
    panel = panels.panels(work)
    records, cases = {}, {}
    for m, pair in pairs.items():
        mark = str(m)
        records[mark], cases[m] = {}, []
        for n, fit in zip(SIZES, pair, strict=True):
            stop()
            label = f"{n}-{m}"
            raw, outcomes = panels.score(fit.weights.parent, fit.row, panel, root/"panels", protocol)
            results = checks.summarize(outcomes)
            receipts = {k: raw[k]["sha256"] for k in panel}
            if n == "book" and (original["fits"][mark] != dict(**fit.identity(), checks=receipts)
                                or original["stats"][mark] != results
                                or not losses[label].items() <= main["fits"][mark].items()):
                raise ValueError("Different control results")
            done = matches.read(fit.weights.parent/"completed.json")
            curve = fit.row["curve"]
            new = done["new_visits"]
            skip = fit.row.get("share_from", {}).get("positions", 0)
            if (skip+new != m*1_000_000
                    or done["train_s"] != sum(r["train_s"] for r in curve[skip//small.scale.BLOCK:])):
                raise ValueError("Inconsistent training cost receipt")
            records[mark][n] = dict(**fit.identity(), params=fit.row["params"], **losses[label],
                                    panels=results, checks=receipts, train_s=sum(r["train_s"] for r in curve),
                                    new_visits=new, new_train_s=done["train_s"])
            cases[m].append(dict(**outcomes, kl=kl[label]))
    gaps, changes = case_changes(cases)
    return dict(panel=sample, protocol=protocol, fits=records, gaps=gaps, changes=changes)


def run(work):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)

    def stop():
        dev.guard(work)
        small.scale.guard(work, work/"v64/size")

    stop()
    pairs = small.cohort(work, 60)
    controls, _, excluded, initial = extra.cohort(work, 60)
    if tuple(pairs) != MARKS or any(controls[m].identity() != pair[0].identity() for m, pair in pairs.items()):
        raise ValueError("Wrong cohort for the paired comparison")
    path, sha, families = opening_book(work, "extra")
    extra.verify_book(matches.book(check(path, sha)), families, initial)
    if sha != excluded["v63/extra/book.json"]:
        raise ValueError("Unverified training exclusions")

    receipts = matches.read(RESULTS/"v64-laws.json")["receipts"]
    stem = work/f"v64/scale-eval/book-{small.SEED}-60m"
    main = check(stem.with_suffix(".json"), receipts["60m"])
    static = check(stem.with_name(stem.name+"-panels.json"), receipts["60m-panels"])
    more = check(work/f"v64/extra-eval/book-{small.SEED}-extra-60m.json", matches.digest(RESULTS/"v64-extra-60m.json"))
    sources = dict(main=matches.digest(main), panels=matches.digest(static), extra=matches.digest(more))
    previous = matches.read(main)
    primary = games(work, pairs, "extra", matches.read(more), stop)
    followup = games(work, pairs, "final", previous, stop)
    outcomes = measure(work, pairs, previous, matches.read(static), stop)
    stop()
    return dict(role="development", seed=small.SEED, sources=sources, primary=primary, original=followup, **outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work.resolve()
    result = run(work)
    path = work/f"v64/scale-eval/book-{small.SEED}-size.json"
    matches.save(path, result)
    print(path, matches.digest(path), result["primary"]["changes"]["60m-10m"]["direct"])


if __name__ == "__main__":
    main()
