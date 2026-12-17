"""Compare continuation streams on matched top-two decisions.

    python -m benchmarks.selfplay.compare_continuations ORIGINAL REPEAT --out comparisons.json

Rows index the original preference. Columns index the repeated preference.
Do not treat all forks as independent. Each opening supplies two colors
and three opponents, and many of the starting histories are identical.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .verify_half_arena import require
from .verify_paired_selfplay import RIVALS, digest, outcomes, verify_rival

LABELS = ("first", "second", "tie", "capped")


def preference(pair):
    first, second = pair[0][0], pair[1][0]
    if "C" in (first, second):
        return 3
    if first == second:
        return 2
    return int("LDW".index(first) < "LDW".index(second))


def compare_pairs(rows):
    """Summarize repeated rollouts while censoring either branch at a cap."""
    matrix = np.zeros((4, 4), dtype=int)
    games = changed = 0
    for initial, repeat in rows:
        for left, right in zip(initial, repeat, strict=True):
            require(left[2:4] == right[2:4], "History or forced choice changed")
            if "C" not in (left[0], right[0]):
                games += 1
                changed += left[0] != right[0]
        matrix[preference(initial), preference(repeat)] += 1
    valid = int(matrix[:3, :3].sum())
    informative = int(matrix[:2, :2].sum())
    flips = int(matrix[0, 1] + matrix[1, 0])
    return dict(forks=len(rows), complete_both=valid, censored=len(rows) - valid,
                both_informative=informative, same_winner=informative - flips,
                reversed=flips, tie_both=int(matrix[2, 2]),
                tie_one=valid - informative - int(matrix[2, 2]),
                transition_counts=matrix.tolist(),
                comparable_games=games, changed_result=changed)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(original, repeat, seeds):
    require(len(set(seeds)) == 2 and min(seeds) >= 0, "Expected two distinct split seeds")
    groups = {}
    all_rows = []
    weights = streams = None
    prefixes = set()
    for seed in seeds:
        left, right = original / str(seed), repeat / str(seed)
        stats = [read(folder / "stats.json") for folder in (left, right)]
        if weights is None:
            weights = stats[0]["weights"]
            streams = [s.get("continuation_seed") for s in stats]
        require(len(set(streams)) == 2, "Expected two different continuation streams")
        book = read(left / "openings.json")
        require(2 <= len(book) <= 12, "Unexpected number of starts")
        for item in book:
            key = tuple(item["uci"][:2])
            require(len(item["uci"]) == 8 and key not in prefixes, "Invalid or repeated prefix")
            prefixes.add(key)
        for i, directory in enumerate((left, right)):
            s = stats[i]
            require(s["seed"] == seed and s["weights"] == weights, "Split or model mismatch")
            require(s.get("continuation_seed") == streams[i], "Unexpected continuation stream")
            path = directory / "openings.json"
            require(read(path) == book, "Different openings")
            if "openings_sha256" in s:
                require(digest(path) == s["openings_sha256"], "Opening digest changed")
        rows, per_rival = [], {}
        for name in RIVALS:
            runs = [verify_rival(folder, name, s[name], book)
                    for folder, s in zip((left, right), stats, strict=True)]
            with (np.load(left / (name + ".npz"), allow_pickle=False) as a,
                  np.load(right / (name + ".npz"), allow_pickle=False) as b):
                require(set(a.files) == set(b.files), "Mismatched archive keys")
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
            matches = list(zip(*runs, strict=True))
            per_rival[name] = compare_pairs(matches)
            rows.extend(matches)
        groups[str(seed)] = dict(openings=len(book), paired=compare_pairs(rows),
                                 original=outcomes([a for a, _ in rows]),
                                 repeat=outcomes([b for _, b in rows]), rivals=per_rival)
        all_rows.extend(rows)
    return dict(continuation_seeds=streams, weights=weights, matrix_labels=list(LABELS),
                note="Null denotes the original stream. Rows refer to the original trial and "
                     "columns to the repeat. A cap censors the entire two-choice comparison. "
                     "Opening histories are reused across rivals and colors.",
                splits=groups, all=compare_pairs(all_rows),
                original=outcomes([a for a, _ in all_rows]),
                repeat=outcomes([b for _, b in all_rows]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("--train-seed", type=int, default=12501)
    parser.add_argument("--test-seed", type=int, default=12502)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = compare(args.original, args.repeat, (args.train_seed, args.test_seed))
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            print(rendered, file=f)
    print(rendered)


if __name__ == "__main__":
    main()
