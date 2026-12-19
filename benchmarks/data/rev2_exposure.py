"""Count actual board overlap within the confirmed 10M and with the filtered 30M."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.data.game_split import _SWAP_COLORS
from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.rev2_scale_read import Selection
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_gate import MANIFEST

# One byte identifies the source interval. The other 35 represent the board exactly.
WIDTH = 36
BANDS = ((0, "first5"), (1, "next5"), (2, "scale10"), (3, "scale20more"))


def records(x, aux, band):
    """Sort first by symmetry class, then actual orientation, then castling and EP."""
    n = len(x)
    if (x.shape != (n, 64) or aux.shape != (n, 2) or x.dtype != np.uint8 or aux.dtype != np.uint8
            or not n or x.max() > 12 or aux[:, 0].max() > 15 or aux[:, 1].max() > 8 or band not in range(4)):
        raise ValueError("Unexpected board representation")
    board = x.reshape(n, 8, 8)
    reverse = _SWAP_COLORS[board[:, ::-1]]
    out = np.empty((n, WIDTH), dtype=np.uint8)
    for j, view in enumerate((board, board[:, :, ::-1], reverse, reverse[:, :, ::-1])):
        flat = view.reshape(n, 64)
        packed = (flat[:, ::2] << 4) | flat[:, 1::2]
        if j == 0:
            out[:, :32] = packed
            out[:, 32] = 0
            continue
        # Four big-endian comparisons implement lexicographic order without fingerprints.
        left = packed.view(">u8")
        right = out[:, :32].view(">u8")
        smaller = left[:, 3] < right[:, 3]
        for k in (2, 1, 0):
            smaller = (left[:, k] < right[:, k]) | ((left[:, k] == right[:, k]) & smaller)
        out[smaller, :32] = packed[smaller]
        out[smaller, 32] = j
    out[:, 33:35] = aux
    out[:, 35] = band
    return out


def distinct(rows):
    if not len(rows):
        raise ValueError("An exposure group is empty")

    def count(width):
        key = rows[:, :width].view(f"V{width}").ravel()
        return 1 + int(np.count_nonzero(key[1:] != key[:-1]))

    return dict(families=count(32), placements=count(33), inputs=count(35))


def summarize(rows):
    if (rows.dtype != np.uint8 or rows.ndim != 2 or rows.shape[1] != WIDTH or not rows.flags.c_contiguous
            or np.any(rows[:, -1] > 3)):
        raise ValueError("Expected complete exposure records")
    rows.view(f"V{WIDTH}").ravel().sort()
    tags = rows[:, -1]
    groups = {name: distinct(rows[tags == i]) for i, name in BANDS}
    groups.update(original10=distinct(rows[tags < 2]), scale30=distinct(rows[tags >= 2]),
                  through_scale10=distinct(rows[tags <= 2]), union=distinct(rows))
    common = {}
    for label, a, b, union in (("halves", "first5", "next5", "original10"),
                               ("original10_scale10", "original10", "scale10", "through_scale10"),
                               ("original10_scale30", "original10", "scale30", "union")):
        common[label] = {k: groups[a][k] + groups[b][k] - groups[union][k] for k in groups[a]}
        if any(not 0 <= n <= min(groups[a][k], groups[b][k]) for k, n in common[label].items()):
            raise ValueError("Inconsistent overlap")
    return dict(distinct=groups, common=common)


def run(work, pin, guard, *, pool=None):
    base = work / "v61/data"
    shards = read(check(base / "manifest20.json", MANIFEST))["shards"]
    selection = Selection(work, pool if pool is not None else work / "v63/scale-pool", pin)
    if len(shards) != 20:
        raise ValueError("Expected 10M training examples")
    rows = np.empty((80 * BLOCK, WIDTH), dtype=np.uint8)
    for i in range(80):
        guard()
        if i < 20:
            item = shards[i]
            with np.load(check(base / item["file"], item["sha256"]), allow_pickle=False) as data:
                x, aux = data["x"], data["aux"]
        else:
            data = selection.load(i-20)
            x, aux = data["x"], data["aux"]
            del data
        if len(x) != BLOCK:
            raise ValueError("Unexpected block size")
        band = int(i >= 10) + int(i >= 20) + int(i >= 40)
        rows[i*BLOCK:(i+1)*BLOCK] = records(x, aux, band)
        print("Read", i+1, "of 80", flush=True)
    guard()
    counts = summarize(rows)
    if counts["distinct"]["scale30"]["families"] != 30_000_000:
        raise ValueError("The filtered prefix contains a repeated placement family")
    return dict(code=digest(Path(__file__)), confirmation=MANIFEST, selection=pin, **counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--selection", required=True)
    p.add_argument("--pool", type=Path, help="Directory of the pinned row selection")
    args = p.parse_args()
    root = args.pool if args.pool is not None else args.work / "v63/scale-pool"

    def guard():
        if any((d/"STOP").exists() for d in (root, args.work/"v63/control", args.work/"v27/control")):
            raise SystemExit("Stop requested")

    guard()
    result = run(args.work, args.selection, guard, pool=root)
    guard()
    save(root / "exposure.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
