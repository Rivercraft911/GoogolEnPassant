"""Divide unused V62 lines by whole four-ply families before comparing players."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

from benchmarks.data.rev2_bundle import BOOKS
from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_sprint import MANIFEST, SPLITS, keys, overlap
from benchmarks.evaluation.rev2_matches import book, digest, read, save


SEED = 630512
CAP = 8
COUNTS = dict(balanced=16, realistic=48, chaotic=32)


def named(groups, *, cap=CAP, counts=COUNTS):
    """Take the scarce balanced entries that displace the fewest realistic slots."""
    available = []
    for i, group in enumerate(groups):
        for k, line in enumerate(group["balanced"][:cap]):
            displaces = k + len(group["realistic"]) >= cap
            available.append((displaces, k, i, line))
    chosen = sorted(available)[:counts["balanced"]]
    used = Counter(i for _, _, i, _ in chosen)
    options = sorted((j + used[i], i, line) for i, group in enumerate(groups)
                     for j, line in enumerate(group["realistic"][:cap - used[i]]))
    if len(chosen) < counts["balanced"] or len(options) < counts["realistic"]:
        return None
    return ([("balanced", line) for _, _, _, line in chosen]
            + [("realistic", line) for _, _, line in options[:counts["realistic"]]])


def divide(records, *, counts=COUNTS, cap=CAP):
    rng = random.Random(SEED)
    groups, occupied = {}, set()
    for category, line in records:
        prefix, branch, root = keys(line)
        if category not in counts or {branch, root} & occupied:
            raise ValueError("Unexpected category or repeated branch")
        occupied.update((branch, root))
        groups.setdefault(prefix, defaultdict(list))[category].append(line)
    chaotic, theory = [], []
    for group in groups.values():
        if "chaotic" in group:
            if len(group) != 1 or len(group["chaotic"]) != 1:
                raise ValueError("Expected distinct chaotic prefixes")
            chaotic.extend(group["chaotic"])
        else:
            for lines in group.values():
                rng.shuffle(lines)
            theory.append(group)
    if len(chaotic) != 2 * counts["chaotic"]:
        raise ValueError("Wrong chaotic opening count")
    rng.shuffle(chaotic)
    middle = len(theory) // 2
    for _ in range(2048):
        rng.shuffle(theory)
        pair = [named(part, counts=counts, cap=cap) for part in (theory[:middle], theory[middle:])]
        if all(pair):
            for i, entries in enumerate(pair):
                entries.extend(("chaotic", line) for line in chaotic[i::2])
                rng.shuffle(entries)
            return dict(zip(SPLITS, pair, strict=True))
    raise ValueError("No balanced assignment by whole family")


def build(work):
    base = work / "v62/openings"
    original = read(check(base / "manifest.json", BOOKS))["books"]
    records, prefixes = [], []
    for name in SPLITS:
        info = original[name]
        lines = book(check(base / (name + ".json"), info["sha256"]))
        records.extend(zip(info["categories"], lines, strict=True))
        prefixes.append([keys(line)[0] for line in lines])
    pools = divide(records)
    hits = overlap([dict(line=line) for group in pools.values() for _, line in group],
                   work / "v61/data", count=20)
    if hits:
        raise ValueError("Training overlap at branch or start")
    first = set(prefixes[0])
    result = dict(source=BOOKS, training=MANIFEST, training_shards=20, seed=SEED, cap=CAP,
                  original_shared=len(first.intersection(prefixes[1])),
                  original_affected=sum(k in first for k in prefixes[1]), books={})
    out = work / "v63/openings"
    out.mkdir(parents=True, exist_ok=True)
    occupied = set()
    for name, pool in pools.items():
        lines = [line for _, line in pool]
        categories = [c for c, _ in pool]
        families = Counter(keys(line)[0] for line in lines)
        if (Counter(categories) != COUNTS or max(families.values()) > CAP
                or occupied.intersection(families)):
            raise ValueError("Category, cap or split changed")
        occupied.update(families)
        path = out / (name + ".json")
        save(path, lines)
        book(path)
        result["books"][name] = dict(sha256=digest(path), categories=categories, counts=COUNTS,
                                     families=len(families), largest=max(families.values()))
    save(out / "manifest.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    info = build(p.parse_args().work)
    for name, spec in info["books"].items():
        print(name, spec["counts"], spec["families"], spec["largest"], spec["sha256"])
