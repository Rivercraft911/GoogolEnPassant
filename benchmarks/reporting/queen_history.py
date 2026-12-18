"""Check experimental roots against the exact 30M and 61M release input prefixes."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np

from benchmarks.data.queen_trial import guard
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import read, save
from gep.board import encode_fen
from gep.training.core import digest


def query_rows(data):
    manifest = read(data / "manifest.json")
    exact, families = {}, {}
    swap = np.array([0, *range(7, 13), *range(1, 7)], np.uint8)
    for group in ("train", "choices", "starts"):
        filename = group + ".json"
        samples = read(check(data / filename, manifest["files"][filename]))
        for i, row in enumerate(samples):
            ident = group, i
            x = encode_fen(row["fen"])[0].reshape(8, 8)
            exact[x.tobytes()] = ident
            rotations = 1 if ((x == 1) | (x == 7)).any() else 4
            for turns in range(rotations):
                r = np.rot90(x, turns)
                for view in (r, r[:, ::-1], swap[r[::-1]], swap[r[::-1, ::-1]]):
                    if families.setdefault(view.tobytes(), ident) != ident:
                        raise ValueError("Overlapping experimental families")
    return exact, families


def find(x, exact, families):
    matches = []
    for i in np.flatnonzero(np.count_nonzero(x, axis=1) <= 4):
        token = x[i].tobytes()
        if token in families:
            matches.append((i, families[token], token in exact))
    return matches


def run(work, trial, out):
    exact, families = query_rows(trial / "data")
    folder = work / "v27/data"
    plan = read(check(folder / "long.json", "e1831f2b5978a88bd7545001fb24b0c031bcb3af473eecdd89d63b46973136b6"))
    screen = read(check(folder / "screen.json", plan["screen_sha256"]))
    archive = work / "v7/ready/180m"
    source = read(check(archive / "manifest.json", plan["manifest"]))
    sweep = read(check(work / "v44/sweep.json", "1d17a5834ea6b5cc84902664522588bfff88f15b263e45c8c7eb569ddf15a824"))
    full = read(check(work / "v7/ready/200m/manifest.json", sweep["manifest"]))
    original = {(r["source_version"], r["source_archive"]): r["file"] for r in full["archives"].values()}
    seen = defaultdict(lambda: defaultdict(set))

    def observe(row, ident, is_exact):
        for model, end in (("book", 30_000_000), ("blunder", 61_000_000)):
            if row < end:
                seen[model]["family"].add(ident)
                if is_exact:
                    seen[model]["exact"].add(ident)

    offset = 0
    for entry in screen["train"]:
        guard(work)
        with np.load(check(folder / entry["file"], entry["sha256"])) as f:
            x = f["x"]
        for i, ident, is_exact in find(x, exact, families):
            observe(offset+i, ident, is_exact)
        offset += len(x)
    matched = {}
    for shard in plan["shards"]:
        for name, begin, end in shard["segments"]:
            guard(work)
            if name not in matched:
                info = plan["sources"][name]
                source_info = source["archives"][name]
                if source_info["source_version"] != "v7" or info["sha256"] != source_info["sha256"]:
                    raise ValueError("Unexpected historical input")
                with np.load(archive / info["file"]) as f:
                    x = f["x"]
                historical_name = original["v7", source_info["source_archive"]]
                if hashlib.sha256(x).hexdigest() != sweep["parts"][historical_name]:
                    raise ValueError("Changed historical placements")
                packed = np.load(check(folder / info["mask"], info["mask_sha256"]))
                mask = np.unpackbits(packed)[:len(x)].astype(bool)
                accepted_index = np.cumsum(mask)-1
                matched[name] = [(accepted_index[i], ident, exact_hit)
                                 for i, ident, exact_hit in find(x, exact, families) if mask[i]]
            for i, ident, exact_hit in matched[name]:
                if begin <= i < end:
                    observe(offset+i-begin, ident, exact_hit)
            offset += end-begin
    if offset != 61_000_000:
        raise ValueError("Incomplete release prefix")
    result = {model: {name: sorted(map(list, hits)) for name, hits in groups.items()}
              for model, groups in seen.items()}
    save(out, dict(seen=result, rows=offset, code=digest(Path(__file__))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "trial", "out"):
        p.add_argument("--"+arg, type=Path, required=True)
    run(**vars(p.parse_args()))
