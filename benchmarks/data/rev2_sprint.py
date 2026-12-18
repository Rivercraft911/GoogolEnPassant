"""Prepare two development books from unused, already graded V61 opening branches."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import random

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_openings import views
from benchmarks.data.rev2_suites import NODES, STOCKFISH, eligible, key_at, select
from benchmarks.evaluation.rev2_matches import book, digest, read, save


SUITES = "8f7073786e83009ba443d51ed059ee7b88ff228919b867ebb102ea339ff02588"
MANIFEST = "62af6d3b7b7408ace2796f549e997d39eacebeaa05740021594ac49bd54306cd"
SCORES = "0117a05fa72b2193ed28e989aa55f7de3959fc15872bce4aad281ea71c0a7097"
SPLITS = ("screen", "final")
COUNTS = {"balanced": 32, "realistic": 64, "chaotic": 32}
SEED = 620118


def source(folder):
    """Verify the pool and replay the original allocation without opening test books."""
    meta = read(check(folder / "manifest.json", SUITES))
    spec = read(check(folder / "inputs.json", meta["inputs"]))
    if spec["engine"] != STOCKFISH or spec["budgets"] != list(NODES):
        raise ValueError("Unexpected engine settings")
    rows = []
    h = hashlib.sha256()
    for start in range(0, len(spec["lines"]), 32):
        path = folder / f"block-{start:05d}.json"
        h.update(path.read_bytes())
        data = read(path)
        if data["inputs"] != meta["inputs"] or data["start"] != start:
            raise ValueError("Unmatched grading block")
        for item, scores in zip(spec["lines"][start:start+32], data["scores"], strict=True):
            rows.append(dict(item, scores=scores))
    if h.hexdigest() != SCORES:
        raise ValueError("Changed opening scores")
    return rows


def keys(line):
    return key_at(line, 4), key_at(line, min(len(line), 10)), key_at(line, len(line))


def overlap(rows, data, *, count=10):
    """Also exclude 10-ply branches in the sprint shards, including reflections."""
    lookup = {v: k for row in rows for k in keys(row["line"])[1:] for v in views(k)}
    hits = set()
    shards = read(check(data / "manifest20.json", MANIFEST))["shards"]
    if not 0 < count <= len(shards):
        raise ValueError("Invalid training prefix")
    for item in shards[:count]:
        with np.load(check(data / item["file"], item["sha256"])) as shard:
            hits.update(lookup.get(x.tobytes()) for x in shard["x"])
    hits.discard(None)
    return hits


def divide(rows, held, counts=COUNTS, *, exclude=()):
    """Allocate scarce balanced lines first. Alternate books within each category."""
    rng = random.Random(SEED)
    occupied = {p for row in held for p in keys(row["line"])[1:]}
    occupied.update(exclude)
    available = [(row, *keys(row["line"])) for row in rows]
    books = {stage: [] for stage in SPLITS}
    for category, count in counts.items():
        group = [r for r in available if eligible(r[0], category)]
        rng.shuffle(group)
        seen = {stage: Counter() for stage in SPLITS}
        for _ in range(count):
            for stage in SPLITS:
                group = [r for r in group if r[2] not in occupied and r[3] not in occupied]
                if not group:
                    raise ValueError(f"Too few distinct {category} branches")
                row, prefix, branch, root = min(group, key=lambda r: seen[stage][r[1]])
                occupied.update((root, branch))
                seen[stage][prefix] += 1
                books[stage].append((category, row))
    for choices in books.values():
        rng.shuffle(choices)
    return books


def build(folder, out):
    rows = source(folder)
    reserved = [r for group in select(rows).values() for r in group]
    hits = overlap(rows, folder.parent / "data")
    result = dict(pool=SUITES, scores=SCORES, seed=SEED, training=MANIFEST,
                  excluded_placements=len(hits), books={})
    out.mkdir(parents=True, exist_ok=True)
    for stage, group in divide(rows, reserved, exclude=hits).items():
        path = out / f"{stage}.json"
        save(path, [r["line"] for _, r in group])
        lines = book(path)
        categories = [name for name, _ in group]
        families = Counter(key_at(x, 4) for x in lines)
        result["books"][stage] = dict(sha256=digest(path), categories=categories,
                                      counts=dict(Counter(categories)), families=len(families),
                                      largest_family=max(families.values()))
    save(out / "manifest.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    work = cli.parse_args().work
    info = build(work / "v61/suites", work / "v62/openings")
    for name, row in info["books"].items():
        print(name, row["sha256"], row["counts"], row["families"], row["largest_family"])
