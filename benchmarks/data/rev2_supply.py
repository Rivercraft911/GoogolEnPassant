"""Count candidate boards and their legal-move coverage. Never export positions or labels."""

import argparse
from collections import Counter
import hashlib
import io
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import PROTECTED, blocked, check
from benchmarks.data.rev2_openings import PINS, views
from benchmarks.data.rev2_sprint import MANIFEST, SUITES, keys
from benchmarks.evaluation.rev2_league import opening_book
from benchmarks.evaluation.rev2_matches import read, save

MASK = "9d826032c5e0d1c304ef175c8442ea401067530a59f062bdc67838d9d6e3b11a"
BANDS = ("2-7", "8-12", "13-24", "25-32")
FIELDS = ("rows", "legal", "scored", "multiple", "different")
BLOCK = 500_000


def shields(work):
    """Cover the Rev 2 protected panels and roots, including supplemental opening branches."""
    held = blocked(work)
    groups = {"panels_and_primary_roots": held.copy()}
    stamps = dict(PROTECTED)
    folder = work / "v61/suites"
    suites = read(check(folder / "manifest.json", SUITES))["suites"]
    sources = [(folder / f"{name}.json", info["sha256"]) for name, info in suites.items()]
    for name in ("screen", "final", "extra"):
        path, sha, _ = opening_book(work, name)
        sources.append((path, sha))
    for path, stamp in sources:
        stamps[str(path.relative_to(work))] = stamp
        for line in read(check(path, stamp)):
            for point, key in zip(("branch", "root"), keys(line)[1:], strict=True):
                if point == "branch" and len(line) <= 10:
                    continue
                group = f"{path.stem}_{point}"
                groups.setdefault(group, set()).update(views(key))
                held.update(views(key))
    return held, stamps, groups


def survivors(x, keep, held):
    if x.shape != (len(keep), 64) or x.dtype != np.uint8 or keep.dtype != np.bool_:
        raise ValueError("Wrong square or mask format")
    # Void records preserve all trailing empty squares in the byte strings.
    raw = np.ascontiguousarray(x).view("V64").ravel().tolist()
    return keep & ~np.fromiter(map(held.__contains__, raw), bool, count=len(raw))


def profile(x, count, scores, keep):
    """Calculate exact counts after exclusions. A tie is still a scored alternative."""
    n = len(count)
    if (x.shape != (n, 64) or scores.shape != (n, 80) or keep.shape != (n,)
            or keep.dtype != np.bool_ or count.shape != (n,)):
        raise ValueError("Wrong row dimensions")
    result = np.zeros((len(BANDS), len(FIELDS)), dtype=np.int64)
    for start in range(0, n, 16384):
        block = slice(start, start + 16384)
        values, legal = scores[block], count[block]
        material = np.count_nonzero(x[block], axis=1)
        known = values >= 0
        scored = np.count_nonzero(known, axis=1)
        if (np.any((material < 2) | (material > 32)) or np.any((legal < 2) | (legal > 80))
                or np.any(scored == 0) or np.any(known & (np.arange(80) >= legal[:, None]))
                or not np.isfinite(values).all() or np.any(values > 1) or np.any(~known & (values != -1))):
            raise ValueError("Invalid material or score support")
        different = values.max(1) > np.where(known, values, 1).min(1)
        group = np.searchsorted([7, 12, 24, 32], material)
        group[~keep[block]] = len(BANDS)
        for j, weights in enumerate([None, legal, scored, scored > 1, different]):
            result[:, j] += np.bincount(group, weights, minlength=5)[:4].astype(np.int64)
    return result


def describe(counts):
    def row(totals):
        return dict(zip(FIELDS, totals.tolist(), strict=True))
    return dict(total=row(counts.sum(0)), by_pieces={k: row(r) for k, r in zip(BANDS, counts, strict=True)})


def scan(folder, items, held, groups, masks=None, stop=None):
    kept = removed = 0
    overlaps = Counter()
    total = np.zeros((len(BANDS), len(FIELDS)), dtype=np.int64)
    for i, item in enumerate(items):
        if stop is not None and stop.exists():
            raise SystemExit("Stop requested")
        data = (folder / item["file"]).read_bytes()
        if item["rows"] != BLOCK or hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Changed source {item['file']}")
        keep = np.ones(BLOCK, bool) if masks is None else np.unpackbits(masks[i]).astype(bool)
        kept += int(keep.sum())
        with np.load(io.BytesIO(data), allow_pickle=False) as part:
            x = part["x"]
            selected = survivors(x, keep, held)
            for pos in x[keep & ~selected]:
                overlaps.update(name for name, group in groups.items() if pos.tobytes() in group)
            removed += int(keep.sum() - selected.sum())
            # Describe the actual fitted sample unchanged. Only filter the future pool.
            total += profile(x, part["count"], part["score"], keep if masks is None else selected)
        del data
        if i == 0 or (i + 1) % 20 == 0:
            print(folder.name, i + 1, kept, removed, flush=True)
    filtered = removed if masks is not None else 0
    if total[:, 0].sum() != kept - filtered or sum(overlaps.values()) < removed:
        raise ValueError("Inconsistent population")
    return dict(before=kept, excluded=filtered, overlaps=removed, by_set=dict(sorted(overlaps.items())),
                **describe(total))


def run(work, out):
    held, stamps, groups = shields(work)
    stop = work / "v63/control/STOP"
    train = work / "v61/data"
    early = read(check(train / "manifest20.json", MANIFEST))["shards"]
    current = scan(train, early, held, groups, stop=stop)
    if current["before"] != 10_000_000:
        raise ValueError("Expected 10M training boards")
    folder = work / "v7/ready/200m"
    proof = read(check(work / "v44/sweep.json", PINS["v44/sweep.json"]))
    archives = read(check(folder / "manifest.json", proof["manifest"]))["archives"]
    masks = np.load(check(work / "v44/keep.npy", MASK), allow_pickle=False)
    parts = [archives[f"part{i:02d}"] for i in range(400)]
    if (set(archives) - {f"part{i:02d}" for i in range(400)} != {"dev", "blind"}
            or masks.shape != (400, BLOCK // 8)
            or masks.dtype != np.uint8 or len({p["sha256"] for p in parts}) != len(parts)):
        raise ValueError("Unexpected archive or mask dimensions")
    print("Current overlap by set", current["by_set"], flush=True)
    pool = scan(folder, parts, held, groups, masks, stop)
    if pool["before"] != 198_188_257:
        raise ValueError("Unexpected V44 candidate count")
    result = dict(training=MANIFEST, archive=proof["manifest"], mask=MASK, exclusions=stamps,
                  current=current, pool=pool)
    save(out, result)
    print(out, current["total"], pool["total"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.work, args.out)
