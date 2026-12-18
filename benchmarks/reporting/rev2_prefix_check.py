"""Leave out supplemental opening lines whose ten-ply branches occur in the training prefix."""
import argparse
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_openings import views
from benchmarks.data.rev2_sprint import MANIFEST, keys
from benchmarks.evaluation.rev2_matches import digest, grouped_interval, read, save
from benchmarks.reporting import rev2_secondary as secondary
from benchmarks.reporting.rev2_gate import contract_data


def branches(work, books):
    """Ignore the transfer book. Reject any actual suite root overlap before reporting sensitivity."""
    candidates, roots = {}, set()
    for name in secondary.BOOKS:
        for i, line in enumerate(books[name][1]):
            _, branch, root = keys(line)
            roots.update(views(root))
            if len(line) > 10:
                for x in views(branch):
                    candidates.setdefault(x, set()).add((name, i))
    lookup = roots | candidates.keys()
    exclude = {name: set() for name in secondary.BOOKS}
    data = work / "v61/data"
    for part in read(check(data / "manifest20.json", MANIFEST))["shards"]:
        with np.load(check(data / part["file"], part["sha256"]), allow_pickle=False) as f:
            hits = lookup.intersection(f["x"].view("V64").ravel().tolist())
        if hits & roots:
            raise ValueError("Supplemental test root in training")
        for x in hits:
            for name, i in candidates[x]:
                exclude[name].add(i)
    return exclude


def filtered(values, families, exclude):
    if values.shape != (3, len(families), 2) or not set(exclude) <= set(range(len(families))):
        raise ValueError("Expected three score bounds per start and a valid exclusion set")
    keep = [i for i in range(len(families)) if i not in exclude]
    if not keep:
        raise ValueError("Empty suite")
    scores = values[:, keep]
    return dict(removed=len(exclude), retained=len(keep), bounds=scores.mean((0, 1)).tolist(),
                by_seed=scores.mean(1).tolist(),
                grouped=grouped_interval(scores.mean(0), [families[i] for i in keep]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--size", choices=("blunder", "book"))
    args = parser.parse_args()
    spec = contract_data(args.contract, args.contract_sha256)
    root, folder = args.work / "v61", args.contract.parent
    books = secondary.books(root, spec)
    excluded = branches(args.work, books)
    print({k: len(v) for k, v in excluded.items()}, flush=True)
    size = args.size
    if size is None:
        return
    path = folder / f"secondary-{size}.json"
    report = read(path)
    grade = folder / f"report-{size}/report.json"
    if report["grade_sha256"] != digest(grade) or report["contract_sha256"] != args.contract_sha256:
        raise ValueError("Different grade or contract")
    players = secondary.identities(spec, args.contract_sha256, read(grade), size)
    comparisons = {}
    for name, removed in excluded.items():
        old = report["suites"][name]
        original, scores = secondary.pooled(root / "matches/suites" / f"{size}-{name}", books[name],
                                            players["candidate"], players["archive"], report["protocol"], suite=True)
        if not secondary.exact(old, dict(openings_sha256=books[name][0], openings=len(books[name][1]), **original)):
            raise ValueError("Different players or match results")
        row = filtered(scores, books[name][2], removed)
        comparisons[name] = dict(all_starts=old["observed_score_bounds"], **row)
        print(name, old["observed_score_bounds"], row["bounds"], flush=True)
    save(folder / f"prefix-check-{size}.json",
         dict(size=size, contract=args.contract_sha256, secondary=digest(path), suites=comparisons))


if __name__ == "__main__":
    main()
