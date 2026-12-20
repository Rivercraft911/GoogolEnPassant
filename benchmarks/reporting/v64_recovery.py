"""Track full lines and endings Book learns, retains and loses relative to L1-long."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as dev, v64_endpoints as endpoints
from benchmarks.evaluation.rev2_league import RIVALS
from benchmarks.evaluation.rev2_matches import digest, l1_long, read, save
from benchmarks.reporting import v64_early as early, v64_panels as panels
from gep.evaluation.puzzles import read_puzzles


SEED = 6411
SCHEDULES = (10, 30, 60)
DRAWS, BOOT = 20_000, 641144


def binary(values, n):
    x = np.asarray(values)
    if x.shape != (n,) or not np.isin(x, (0, 1)).all():
        raise ValueError("Incomplete or nonbinary panel")
    return x.astype(bool)


def difference(before, after):
    """A paired bootstrap of binary differences needs only their three counts."""
    if before.shape != after.shape or before.ndim != 1 or before.dtype != bool or after.dtype != bool:
        raise ValueError("Expected paired flags")
    n = len(before)
    if not n:
        return None
    lost = int((before & ~after).sum())
    gained = int((after & ~before).sum())
    probabilities = np.array([lost, gained, n-lost-gained])/n
    minus, plus, _ = np.random.default_rng(BOOT).multinomial(n, probabilities, size=DRAWS).T
    return dict(n=n, retained=int((after & before).sum()), lost=lost, gained=gained,
                change=(gained-lost)/n, ci95=np.quantile((plus-minus)/n, [.025, .975]).tolist())


def breakdown(data, n):
    l1, pawn = (binary(data[k], n) for k in ("l1", "pawn"))
    students = {m: binary(data[m], n) for m in sorted(k for k in data if type(k) is int)}
    if not students or 10 not in students:
        raise ValueError("Missing student control")
    results = {}
    for m, flags in students.items():
        outcome = dict(solved=int(flags.sum()), missed_by_both=int((flags & ~l1 & ~pawn).sum()))
        for k, rival in (("l1", l1), ("pawn", pawn)):
            outcome[k] = dict(both=int((flags & rival).sum()), book_only=int((flags & ~rival).sum()),
                              rival_only=int((rival & ~flags).sum()), neither=int((~flags & ~rival).sum()))
        results[str(m)] = outcome
    pairs = set(pairwise(students)) | {(10, m) for m in students if m > 10}
    changes = {}
    for a, b in sorted(pairs):
        old, new = students[a], students[b]
        changes[f"{b}m-{a}m"] = dict(all=difference(old, new), l1_solved=difference(old[l1], new[l1]),
                                     l1_missed=difference(old[~l1], new[~l1]))
    return dict(n=n, l1=int(l1.sum()), pawn=int(pawn.sum()), both_missed=int((~l1 & ~pawn).sum()),
                students=results, changes=changes)


def describe(cases, puzzles):
    out = {field: breakdown({k: row[field] for k, row in cases.items()}, panels.COUNTS[field])
           for field in ("puzzles", "wins", "draws")}
    plies = np.array([len(row["Moves"].split()) for row in puzzles])
    if len(plies) != panels.COUNTS["puzzles"] or (plies <= 0).any() or (plies % 2).any():
        raise ValueError("Incomplete solver turns")
    for turns in range(1, 5):
        selected = np.minimum(plies//2, 4) == turns
        if not selected.any():
            raise ValueError("Empty puzzle length group")
        data = {k: np.asarray(row["puzzles"])[selected] for k, row in cases.items()}
        key = "four_plus" if turns == 4 else str(turns)
        out["puzzles_"+key] = breakdown(data, int(selected.sum()))
    return out


def opponent(name, work, cache, checks, protocol):
    from gep.play import load_player
    file, sha = RIVALS[name]
    path = check(work/file, sha)
    inputs = dict(weights=sha, name=name, protocol=dev.stamp(protocol))
    location = cache/dev.stamp(inputs)
    location.mkdir(parents=True, exist_ok=True)
    cases, checksums = {}, {}
    model = None
    for panel in ("puzzles", "endgames"):
        endpoints.guard(work)
        dest = location/(panel+".json")
        if not dest.is_file():
            if model is None:
                model = l1_long(path) if name == "l1" else load_player(path, arch="pawn")
            stats, values = checks[panel](model)
            row = dict(identity=inputs, panel=panel, summary=stats, cases=values)
            save(dest, dict(record=row, sha256=dev.stamp(row)))
        receipt = read(dest)
        row = receipt["record"]
        if row["identity"] != inputs or row["panel"] != panel or receipt["sha256"] != dev.stamp(row):
            raise ValueError("Different opponent or panel")
        print(name, panel, row["summary"], flush=True)
        checksums[panel] = receipt["sha256"]
        cases.update(row["cases"])
    return dict(weights=sha, checks=checksums), cases


def join_fits(main, forks):
    """The 2M, 4M and 8M branches have their own verified checkpoint at the split."""
    series = endpoints.cohort(main[-1], main[:-1])
    donor = main[0]
    short = endpoints.cohort(donor, forks)
    for fit in forks:
        split = fit.row["prefix_blocks"]
        expected = donor.row["curve"][:split]
        # early.endpoint checks the copied state and the hash it adds to this one row.
        if not 0 < split == 3*len(fit.row["shards"])//4 or len(expected) != split:
            raise ValueError("Different diagnostic split")
        boundary = fit.row["curve"][split-1].copy()
        if (not boundary.pop("prefix_state_sha256", None) or boundary != expected[-1]
                or fit.row["curve"][:split-1] != expected[:-1]):
            raise ValueError("Different diagnostic history")
    fits = {**short, **series}
    if len({fit.row["weights_sha256"] for fit in fits.values()}) != len(main)+len(forks):
        raise ValueError("Duplicate fitted player")
    return fits


def cohort(work, through):
    endpoints.guard(work)
    if through not in SCHEDULES:
        raise ValueError("Unexpected final budget")
    main = [endpoints.finished(work, work/f"v64/scale/book-{SEED}-{m}m") for m in SCHEDULES if m <= through]
    early_fits = [early.endpoint(work, SEED, m, main[0]) for m in early.EARLY]
    fits = join_fits(main, early_fits)
    if tuple(fits) != early.EARLY + SCHEDULES[:SCHEDULES.index(through)+1]:
        raise ValueError("Unexpected cohort")
    return fits


def measure(work, through):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work/"v64/scale-eval"
    fits = cohort(work, through)
    protocol = panels.cpu_protocol()
    checks = dev.panels(work)
    existing = read(root/f"book-{SEED}-{through}m-panels.json")
    if (existing["role"] != "development" or existing["seed"] != SEED or existing["millions"] != through
            or existing["protocol"] != protocol):
        raise ValueError("Different main series")
    records, cases = {}, {}
    for m, fit in fits.items():
        endpoints.guard(work)
        raw, cases[m] = dev.score(fit.weights.parent, fit.row, checks, root/"panels", protocol)
        records[str(m)] = dict(**fit.identity(), checks={k: raw[k]["sha256"] for k in checks})
        stats = panels.summarize(cases[m])
        if m in SCHEDULES and (existing["fits"][str(m)] != records[str(m)]
                               or existing["stats"][str(m)] != stats):
            raise ValueError("Different main panel results")
    for name in ("l1", "pawn"):
        records[name], cases[name] = opponent(name, work, root/"rival-panels", checks, protocol)
    endpoints.guard(work)
    source = check(work/dev.PUBLIC, dev.SOURCES[dev.PUBLIC])
    puzzles = read_puzzles(source)
    result = dict(role="development", seed=SEED, through=through, draws=DRAWS, bootstrap_seed=BOOT,
                  fits=records, protocol=protocol, outcomes=describe(cases, puzzles))
    return result, puzzles, {name: row["puzzles"] for name, row in cases.items()}


def run(work, through):
    return measure(work, through)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--through", type=int, choices=SCHEDULES, required=True)
    args = parser.parse_args()
    report = run(args.work.resolve(), args.through)
    dest = args.work/f"v64/scale-eval/book-{SEED}-recovery-{args.through}m.json"
    save(dest, report)
    print(dest, digest(dest))


if __name__ == "__main__":
    main()
