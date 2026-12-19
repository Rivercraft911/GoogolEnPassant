"""Build a portable 180M row selection without copying positions or requesting compute."""

import argparse
from collections import Counter
import ctypes
import hashlib
import io
from pathlib import Path
import subprocess
import tempfile

import chess
import numpy as np

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.rev2_openings import PINS, replay
from benchmarks.data.rev2_supply import MASK, describe, profile, shields
from benchmarks.evaluation.rev2_guardrails import SOURCES
from benchmarks.evaluation.rev2_matches import digest, read, save
from gep.board import encode_fen

TARGET = 180_000_000
OLD = {
    "v5/data/dev.npz": "4ab63935d402a979e46f668e9e5bc55c0bbbffea798cd5d4b0af272188ff6e4b",
    "v5/data/blind.npz": "af7f80031ad70e521971c11b3e8b99736e897491094b65144a3eff039b32982d",
    "v6/data/dev.npz": "cdf0b06a718056153381f8dfdeb53b74f8b7b335e186af7eb8fb5ca905303fdb",
    "v6/data/blind.npz": "2412acb33d4182bc2c19186d230b7906956b754e2415b7b7131c1a8b9c72e4fd",
}
PAIRS = "v61/data/pairdev/pairs.npz"
PAIR_SHA = "fdd9dccf504d646f36934356490b7675ae264789c9b2a83e0f496268ff74a77b"
PUBLIC = "v15/puzzles/cache/eba9a6031600f42a6d162da1b6cfe383335c2b7131abf55df131b315f1fbee52.npz"


def scanner(work, temp):
    """Use the exact V27 four-symmetry placement scanner, compiled from its pinned source."""
    sha = read(check(work / "v27/data/long.json", PINS["v27/data/long.json"]))["gate"]
    src = check(work / "v27/data/wide.c", sha)
    lib = temp / "placements.dylib"
    subprocess.run(["cc", "-O3", "-dynamiclib", str(src), "-o", str(lib)], check=True)
    native = ctypes.CDLL(str(lib))
    integer, pointer = ctypes.c_int, ctypes.c_void_p
    native.scan.argtypes = [integer, pointer, pointer, pointer, integer, integer, pointer, integer]
    native.scan.restype = None
    native.nkeys.restype = ctypes.c_long
    native.init()
    return native, sha


def scan(native, x, moves, count, *, protect=False, mask=None):
    n = len(x)
    if (not 0 < n <= BLOCK or x.shape != (n, 64) or moves.ndim != 3 or moves.shape[0] != n
            or moves.shape[2] != 2 or not 1 <= moves.shape[1] <= 255 or count.shape != (n,)
            or any(a.dtype != np.uint8 or not a.flags.c_contiguous for a in (x, moves, count))
            or x.max() > 12 or count.max() > moves.shape[1] or moves.max() > 63):
        raise ValueError("Invalid scanner inputs")
    if mask is not None and (mask.dtype != np.bool_ or mask.shape != (n,) or protect):
        raise ValueError("Invalid eligibility mask")
    flags = np.zeros(n, np.uint8) if mask is None else np.ascontiguousarray(~mask, dtype=np.uint8)
    if protect and native.nkeys() + 4 * (n + int(count.sum())) >= 1 << 27:
        raise ValueError("Placement table capacity")
    native.scan(n, x.ctypes.data, moves.ctypes.data, count.ctypes.data, moves.shape[1],
                2 if protect else 0, flags.ctypes.data, 0)
    return flags


def potential_moves(x):
    """Stored placements have lost rights and EP. Conservatively include possible castles and EP."""
    board = chess.Board.empty()
    for square, value in enumerate(x):
        if value:
            board.set_piece_at(square, chess.Piece((int(value) - 1) % 6 + 1, bool(value <= 6)))
    board.castling_rights = board.rooks & board.occupied_co[chess.WHITE] & chess.BB_RANK_1
    moves = {(m.from_square, m.to_square) for m in board.legal_moves}
    for square in board.pieces(chess.PAWN, chess.BLACK):
        if chess.square_rank(square) == 4 and not x[square + 8]:
            board.ep_square = square + 8
            moves.update((m.from_square, m.to_square) for m in board.generate_legal_ep())
    return sorted(moves)


def protect_placements(native, x):
    x = np.ascontiguousarray(x, dtype=np.uint8)
    if x.ndim != 2 or x.shape[1] != 64 or x.max() > 12:
        raise ValueError("Invalid panel squares")
    counts = np.zeros(len(x), np.uint8)
    moves = np.zeros((len(x), 255, 2), np.uint8)
    for i, row in enumerate(x):
        possible = potential_moves(row)
        if possible:
            counts[i] = len(possible)
            moves[i, :len(possible)] = possible
    scan(native, x, moves, counts, protect=True)


def holdout_books(work, expected):
    """Bind additional evaluation roots before selecting any positions for scale training."""
    folder = work / "v63/scale-openings"
    report = read(check(folder/"manifest.json", expected))
    suites = report["suites"]
    if set(suites) != {"realistic", "balanced", "chaotic"}:
        raise ValueError("Expected all three evaluation suites")
    pinned = {}
    for name, info in suites.items():
        path = check(folder/f"{name}.json", info["sha256"])
        if info["starts"] <= 0 or len(read(path)) != info["starts"]:
            raise ValueError("Truncated opening file")
        pinned[str(path.relative_to(work))] = info["sha256"]
    return pinned


def protect(native, work, holdout=None):
    screen = read(check(work / "v27/data/screen.json", PINS["v27/data/screen.json"]))
    _, sources, _ = shields(work)
    sources.update(OLD)
    sources[PUBLIC] = screen["puzzles"]
    sources["v27/data/dev.npz"] = screen["dev"]["sha256"]
    sources[PAIRS] = PAIR_SHA
    sources.update({k: v for k, v in SOURCES.items() if k.startswith("v60/")})
    if holdout:
        sources.update(holdout_books(work, holdout))
    for name, sha in sources.items():
        path = check(work / name, sha)
        if name.startswith("v60/"):
            protect_placements(native, [encode_fen(fen)[0] for fen in read(path)])
        elif path.suffix == ".json":
            lines = read(path)
            starts = [replay(line[:k])[1] for line in lines for k in sorted({min(10, len(line)), len(line)})]
            protect_placements(native, starts)
        else:
            with np.load(path, allow_pickle=False) as z:
                if name == PUBLIC:
                    scan(native, z["pieces"], z["moves"], z["count"].astype(np.uint8), protect=True)
                elif name == PAIRS or name.startswith("v61/"):
                    protect_placements(native, z["x"])
                else:
                    scan(native, z["x"], z["m"], z["count"], protect=True)
    return sources


def segments(sizes, width=BLOCK):
    """Map output batches to half-open ranges in the selected rows of each source."""
    if width <= 0 or any(k < 0 for k in sizes):
        raise ValueError("Invalid sizes")
    result, batch, left = [], [], width
    for i, n in enumerate(sizes):
        pos = 0
        while pos < n:
            take = min(left, n - pos)
            batch.append([i, pos, pos + take])
            pos += take
            left -= take
            if not left:
                result.append(batch)
                batch, left = [], width
    if batch:
        raise ValueError("Unexpected final partial shard")
    return result


def build(work, out, native, code, *, holdout=None):
    folder = work / "v7/ready/200m"
    proof = read(check(work / "v44/sweep.json", PINS["v44/sweep.json"]))
    parts = read(check(folder / "manifest.json", proof["manifest"]))["archives"]
    base = np.load(check(work / "v44/keep.npy", MASK), allow_pickle=False)
    if base.shape != (400, BLOCK // 8) or base.dtype != np.uint8:
        raise ValueError("Invalid keep mask")
    excluded = protect(native, work, holdout)
    inputs = dict(sources=proof["manifest"], base=MASK, excluded=excluded,
                  scanner=code, protected_keys=native.nkeys(), target=TARGET)
    if holdout:
        inputs["holdout"] = holdout
    save(out / "inputs.json", inputs)
    print("Protected hashes", native.nkeys(), flush=True)
    result = np.zeros_like(base)
    sizes, totals = [], Counter()
    stats = 0
    left = TARGET
    for i in range(len(base)):
        if (work / "v63/control/STOP").exists() or (out / "STOP").exists():
            raise SystemExit("Stop requested")
        part = parts[f"part{i:02d}"]
        data = (folder / part["file"]).read_bytes()
        if part["rows"] != BLOCK or hashlib.sha256(data).hexdigest() != part["sha256"]:
            raise ValueError("Different training source")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            x, legal = z["x"], z["count"]
            flags = scan(native, x, z["m"], legal, mask=np.unpackbits(base[i]).astype(bool))
            counts = np.bincount(flags, minlength=4).tolist()
            totals.update(dict(zip(("eligible", "v44", "root", "child"), counts, strict=True)))
            keep = flags == 0
            if counts[0] > left:
                keep[np.flatnonzero(keep)[left:]] = False
            sizes.append(int(keep.sum()))
            left -= sizes[-1]
            if sizes[-1]:
                stats += profile(x, legal, z["score"], keep)
            result[i] = np.packbits(keep)
        del data
        if i % 20 == 19:
            print(i + 1, totals, "selected", TARGET - left, flush=True)
    if left or stats[:, 0].sum() != TARGET or np.any(result & ~base):
        raise ValueError("Insufficient eligible rows or incorrect selection")
    path = out / "selected.npy"
    if path.exists():
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), result)
    else:
        with (out / "selected.tmp").open("wb") as f:
            np.save(f, result, allow_pickle=False)
        (out / "selected.tmp").replace(path)
    counts = [int(np.unpackbits(row).sum()) for row in np.load(path, allow_pickle=False)]
    if counts != sizes:
        raise ValueError("Stored row counts changed")
    plan = dict(inputs=digest(out / "inputs.json"), mask=digest(path), counts=counts, batches=segments(sizes))
    save(out / "plan.json", plan)
    report = dict(**inputs, mask=plan["mask"], plan=digest(out / "plan.json"), shards=len(plan["batches"]),
                  filtered=dict(totals), reserve=totals["eligible"] - TARGET, selected=describe(stats))
    save(out / "summary.json", report)
    print(report["filtered"], report["selected"]["total"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout", help="Digest of the additional preselected opening manifest")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as folder:
        native, sha = scanner(args.work, Path(folder))
        build(args.work, args.out, native, sha, holdout=args.holdout)


if __name__ == "__main__":
    main()
