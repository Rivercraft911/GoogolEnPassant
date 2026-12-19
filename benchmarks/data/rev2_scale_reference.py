"""Check the future comparison starts and replies against the completed 10M training set."""

import argparse
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.rev2_openings import placement
from benchmarks.data.rev2_scale_openings import COUNT, SUITE_NAMES, encoded, position_after
from benchmarks.data.rev2_scale_pool import scan, scanner
from benchmarks.data.rev2_sprint import MANIFEST
from benchmarks.data.rev2_suites import key_at
from benchmarks.evaluation.rev2_matches import book, digest, read, save
from benchmarks.reporting.rev2_scale_labels import rebuild
from gep.board import legal_moves

OPENINGS = "eefc83a5a3f94db30685b6cb8b28d960904576230f7221e998de208f6b7d8191"


def summarize(labels, positions, prefixes):
    """Keep the original file order. No game scores or player choices enter the selection."""
    if (positions.shape != prefixes.shape or positions.shape != (len(labels),) or not labels
            or not np.isin([positions, prefixes], [0, 2, 3]).all()):
        raise ValueError("Expected two complete scans")
    result = dict(starts=len(labels), families=len(set(labels)),
                  start_hits=int((positions == 2).sum()), reply_only=int((positions == 3).sum()),
                  prefix_hits=int((prefixes > 0).sum()))
    for label, mask in (("start_clean", positions == 0), ("both_clean", (positions | prefixes) == 0)):
        result[label] = dict(starts=int(mask.sum()), families=len({labels[i] for i in np.flatnonzero(mask)}),
                             mask_sha256=hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest())
    return result


def neighborhood(board):
    """Generate actual piece placements for the start and every supported move."""
    children = set()
    for _, move in legal_moves(board, False):
        board.push(move)
        children.add(placement(board))
        board.pop()
    return placement(board), children


def contact(board, roots, successors):
    key, children = neighborhood(board)
    if key in roots or key in successors:
        return 2, key in roots
    return (3 if children & roots or children & successors else 0), False


def original(work, probes, hits):
    """Use hashes to find candidates, then re-create their neighborhoods with chess rules."""
    root = work/"v61/data"
    plan = read(check(root/"manifest20.json", MANIFEST))
    if len(plan["shards"]) != 20:
        raise ValueError("Expected the 10M comparison files")
    roots, successors = set(), set()
    n = contacts = 0
    for i, row in enumerate(plan["shards"]):
        if any((work/path/"STOP").exists() for path in ("v63/control", "v63/scale-openings", "v61")):
            raise InterruptedError("Overlap check stopped")
        if row["rows"] != BLOCK or row["file"] != f"shard{i:02d}.npz":
            raise ValueError("Different reference block")
        with np.load(check(root/row["file"], row["sha256"]), allow_pickle=False) as data:
            x, m, counts = (data[k] for k in ("x", "m", "count"))
            n += len(x)
            ids = np.flatnonzero(scan(probes, x, m, counts) > 1)
            if len(ids):
                scan(hits, x[ids], m[ids], counts[ids], protect=True)
                contacts += len(ids)
                for j, aux in zip(ids, data["aux"][ids], strict=True):
                    key, children = neighborhood(rebuild(x[j], aux))
                    roots.add(key)
                    successors.update(children)
        print(i+1, "of 20 blocks checked", flush=True)
    return n, contacts, roots, successors


def run(work):
    folder = work/"v63/scale-openings"
    spec = read(check(folder/"manifest.json", OPENINGS))
    lines, groups = [], {}
    for name in SUITE_NAMES:
        suite = spec["suites"][name]
        rows = book(check(folder/f"{name}.json", suite["sha256"]))
        labels = [key_at(row, 4) for row in rows]
        if len(rows) != COUNT or len(set(labels)) != suite["families"]:
            raise ValueError("Wrong opening group")
        groups[name] = labels
        lines.extend(rows)
    tests = lines + [line[:10] for line in lines]
    boards = encoded([dict(line=line) for line in tests])
    with tempfile.TemporaryDirectory(dir=folder) as a, tempfile.TemporaryDirectory(dir=folder) as b:
        probes, code = scanner(work, Path(a))
        hits, again = scanner(work, Path(b))
        if code != spec["scanner"] or code != again:
            raise ValueError("Different placement checks")
        scan(probes, *boards, protect=True)
        n, contacts, roots, successors = original(work, probes, hits)
        flags = scan(hits, *boards)
    expected, direct = zip(*(contact(position_after(line), roots, successors) for line in tests))
    if n != 10_000_000 or not np.array_equal(flags, expected):
        raise ValueError("Incomplete reference check or inconsistent placements")
    starts, prefixes = np.split(flags, 2)
    results = {}
    for i, name in enumerate(SUITE_NAMES):
        rows = slice(i*COUNT, (i+1)*COUNT)
        results[name] = summarize(groups[name], starts[rows], prefixes[rows])
        results[name]["direct_starts"] = sum(direct[rows])
        results[name]["direct_prefixes"] = sum(direct[len(lines):][rows])
    return dict(openings=OPENINGS, manifest=MANIFEST, code=digest(Path(__file__)), scanner=code,
                rows=n, contacts=contacts, suites=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    out = args.work/"v63/scale-openings/reference-checked.json"
    save(out, run(args.work))
    print(out.name, digest(out))


if __name__ == "__main__":
    main()
