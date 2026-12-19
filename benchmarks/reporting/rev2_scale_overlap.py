"""Check both policy-loss panels against each prefix of the proposed 180M input order."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import BLOCK, PROTECTED, check
from benchmarks.data.rev2_openings import views
from benchmarks.data.rev2_scale_read import Selection
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_generalization as general
from benchmarks.reporting.rev2_endpoints import DEV, PANEL, RESULTS


MARKS = (10, 30, 60, 100, 120, 180)


def lookup(panels):
    """Preserve duplicate panel rows. Count each row only once across all views."""
    out = {}
    for name, boards in panels.items():
        for i, row in enumerate(boards):
            for key in set(views(row.tobytes())):
                out.setdefault(key, []).append((name, i))
    return out


def scan(keys, x, offset, first):
    if x.dtype != np.uint8 or x.shape != (len(x), 64) or not x.flags.c_contiguous:
        raise ValueError("Expected contiguous piece placements")
    for i, key in enumerate(x.view("V64").ravel().tolist(), start=offset+1):
        if key in keys:
            for name, index in keys[key]:
                if not first[name][index]:
                    first[name][index] = i


def audit(work, guard):
    reference = read(RESULTS / "v63-size-generalization.json")
    data, stamps, skipped = general.sample(work, guard)
    if stamps != reference["ids"] or skipped != reference["skipped"]:
        raise ValueError("Different sample")
    with np.load(check(work / DEV, PROTECTED[DEV])) as archive:
        panels = {PANEL: data[PANEL]["x"], "v59": archive["x"]}
    keys = lookup(panels)
    first = {name: np.zeros(len(x), dtype=np.int64) for name, x in panels.items()}
    sha = digest(RESULTS / "v63-scale-pool.json")
    folder = work / "v63/scale-pool"
    selection = Selection(work, folder, sha)
    cursor = 0
    for part, count in enumerate(selection.plan["counts"]):
        guard()
        if not count:
            continue
        item = selection.sources[f"part{part:02d}"]
        raw = (selection.folder / item["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("Archive changed")
        with np.load(io.BytesIO(raw)) as source:
            x = source["x"]
        del raw
        if x.shape != (BLOCK, 64):
            raise ValueError("Wrong source size")
        selected = x[np.unpackbits(selection.mask[part]).astype(bool)]
        if len(selected) != count:
            raise ValueError("Invalid prefix size")
        scan(keys, selected, cursor, first)
        cursor += count
        if part % 40 == 0:
            print(cursor, {k: np.count_nonzero(v) for k, v in first.items()}, flush=True)
    if cursor != 180_000_000:
        raise ValueError("Incomplete scale data")
    result = {}
    for name, ids in first.items():
        result[name] = dict(boards=len(ids), first=int(ids[ids > 0].min()) if ids.any() else None,
                            by_million={str(n): int(np.count_nonzero((ids > 0) & (ids <= n*1_000_000)))
                                        for n in MARKS})
    return dict(selection=sha, development=PROTECTED[DEV], sample=stamps,
                placements=cursor, orientations=4, panels=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.work.resolve()

    def guard():
        if any((root / path).exists() for path in ("v27/control/STOP", "v63/control/STOP",
                                                  "v63/size/STOP", "v63/scale-pool/STOP")):
            raise SystemExit("Stop requested")

    save(args.out, audit(root, guard))
