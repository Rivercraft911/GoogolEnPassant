"""Check roots and every legal child against both signed training archives."""

import hashlib
import json
from pathlib import Path
import tempfile

import chess
import numpy as np

from benchmarks.data.game_split import _SWAP_COLORS
from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.rev2_sprint import MANIFEST
from benchmarks.data.v64_holdout_openings import SCALE, SCALE_BOOK, guard
from benchmarks.data.v64_holdout_panels import puzzle_path
from benchmarks.evaluation.rev2_matches import digest, read, save
from gep.board import encode_fen

LEGACY = "93d6ad271ce9c54ca87f1848425ae7c7046838a8fb4696747660eb49fc49abd2"
V46 = {
    "candidate": "7738b50159a36a7672fe9bec4509c368e709c12f09703354641279b5ac56768f",
    "diagnostic": "5a2d5233e56a8798b894ee1e7b269c37e067da2c4a94cad5f253c3879523c22f",
}
FILES = ("grades/inputs.json", "puzzle-candidates.json", "endgame-candidates.json")
SCOPES = ("openings", "puzzles", "endings", "ten_ply")


def candidates(out):
    return (read(out / FILES[0])["lines"], read(out / FILES[1]), read(out / FILES[2]))


def boards(section, row):
    if section == "puzzles":
        path = puzzle_path(row["original"])
        if path is None:
            raise ValueError("Ineligible puzzle")
        return path
    if section == "endings":
        return [chess.Board(row["fen"])]
    board = chess.Board()
    line = row["line"][:10] if section == "ten_ply" else row["line"]
    for uci in line:
        if not board.push_uci(uci):
            raise ValueError("Invalid opening")
    return [board]


def raw(board):
    """Absolute placement. All four orientations are equivalent in the audit."""
    cells = bytearray(64)
    for color, offset in ((chess.WHITE, 0), (chess.BLACK, 6)):
        for kind in chess.PIECE_TYPES:
            for square in chess.scan_forward(board.pieces_mask(kind, color)):
                cells[square] = kind + offset
    return cells


def pack(x):
    """Lossless canonical keys compatible with the V45 public-history mask."""
    inverse = _SWAP_COLORS[x[:, np.arange(64) ^ 56]]
    keys = []
    for view in (x, inverse):
        for a in (view, view.reshape(-1, 8, 8)[:, :, ::-1].reshape(-1, 64)):
            packed = np.ascontiguousarray(a[:, ::2] * 16 + a[:, 1::2])
            keys.append(packed.view("V32").ravel())
    return np.sort(np.column_stack(keys), axis=1)[:, 0].copy()


def unpack(packed):
    raw = packed.view(np.uint8).reshape(-1, 32)
    x = np.empty((len(raw), 64), dtype=np.uint8)
    x[:, ::2], x[:, 1::2] = raw >> 4, raw & 15
    return x


def expand(work, cases):
    """Use python-chess to materialize all legal child positions, including captures."""
    all_keys, sizes, sections = [], [], {}
    for section, group in zip(SCOPES, [*cases, cases[0]], strict=True):
        start = len(sizes)
        for offset in range(0, len(group), 128):
            guard(work)
            buf = bytearray()
            for item in group[offset:offset+128]:
                first = len(buf)
                for board in boards(section, item):
                    buf.extend(raw(board))
                    for move in list(board.legal_moves):
                        board.push(move)
                        buf.extend(raw(board))
                        board.pop()
                sizes.append((len(buf) - first) // 64)
            all_keys.append(pack(np.frombuffer(buf, np.uint8).reshape(-1, 64)))
        sections[section] = slice(start, len(sizes))
        print("Expanded", len(group), section, flush=True)
    return np.concatenate(all_keys), np.cumsum([0, *sizes], dtype=np.int64), sections


def legacy_data(work):
    root = work / "v61/data"
    manifest = read(check(root / "manifest20.json", MANIFEST))["shards"]
    if len(manifest) != 20:
        raise ValueError("Incomplete V61 training manifest")
    for i, row in enumerate(manifest):
        guard(work)
        if row["rows"] != BLOCK or row["file"] != f"shard{i:02d}.npz":
            raise ValueError("Wrong V61 shard")
        with np.load(check(root / row["file"], row["sha256"]), allow_pickle=False) as z:
            arrays = tuple(z[k] for k in ("x", "m", "count"))
        if len(arrays[0]) != BLOCK:
            raise ValueError("Truncated V61 shard")
        yield arrays, np.ones(BLOCK, dtype=bool)


def archives(work):
    from benchmarks.data.rev2_scale_openings import selected_parts
    from benchmarks.data.rev2_scale_read import Selection
    selection = Selection(work, work / "v63/scale-holdout", SCALE)
    yield "historic", 10_000_000, legacy_data(work)
    yield "scale", 180_000_000, selected_parts(selection, lambda: guard(work))


def old_panels(work, native):
    """Also protect the pretraining development panel, other guarded books and previous endings."""
    from benchmarks.data.rev2_scale_pool import protect, protect_placements
    sources = protect(native, work, SCALE_BOOK)
    summary = read(check(work / "v63/scale-holdout/summary.json", SCALE))
    if sources != summary["excluded"] or native.nkeys() != summary["protected_keys"]:
        raise ValueError("Incomplete pre-existing placement masks")
    for name, sha in V46.items():
        with check(work / "v46" / (name + ".jsonl"), sha).open() as f:
            rows = [encode_fen(json.loads(line)["fen"])[0] for line in f]
        for i in range(0, len(rows), 4096):
            guard(work)
            protect_placements(native, rows[i:i+4096])


def query(native, packed, *, insert=False):
    """The test neighborhoods were already expanded. Do not walk to a second ply."""
    from benchmarks.data.rev2_scale_pool import scan
    n = len(packed)
    no_moves = np.zeros((n, 1, 2), np.uint8)
    return scan(native, unpack(packed), no_moves, np.zeros(n, np.uint8), protect=insert) > 1


def by_case(hits, offsets, sections):
    if offsets[0] or offsets[-1] != len(hits) or (np.diff(offsets) <= 0).any():
        raise ValueError("Incomplete case boundaries")
    any_hit = np.logical_or.reduceat(hits, offsets[:-1])
    return {k: any_hit[s].tolist() for k, s in sections.items()}


def signature(keys, offsets):
    return dict(keys=hashlib.sha256(keys.tobytes()).hexdigest(),
                offsets=hashlib.sha256(offsets.tobytes()).hexdigest())


def audit(work, out, expanded, *, verify=False):
    """Check both archives. The second pass fails immediately on any reserved hit."""
    from benchmarks.data.rev2_scale_pool import scan, scanner
    keys, offsets, sections = expanded
    old = np.memmap(check(work / "v45/exclusions.bin", LEGACY), mode="r", dtype="V32")
    guard(work)
    with tempfile.TemporaryDirectory(dir=out) as a, tempfile.TemporaryDirectory(dir=out) as b:
        probes, src = scanner(work, Path(a))
        contacts, same = scanner(work, Path(b))
        if same != src or probes.nkeys() or contacts.nkeys():
            raise ValueError("Expected separate empty placement tables")
        old_panels(work, contacts)
        chunks = [slice(i, min(i+BLOCK, len(keys))) for i in range(0, len(keys), BLOCK)]
        # Ten-ply prefixes are measured separately. Only endpoints and decision
        # paths are mandatory, so do not include these prefixes in verification.
        required = offsets[sections["ten_ply"].start]
        hits = np.zeros(len(keys), bool)
        for s in chunks:
            guard(work)
            part = keys[s]
            matches = old[np.minimum(old.searchsorted(part), len(old)-1)] == part
            hits[s] = matches | query(contacts, part)
            end = min(s.stop, required) if verify else s.stop
            if end > s.start:
                query(probes, keys[s.start:end], insert=True)
        if verify and hits[:required].any():
            raise ValueError("Reserved placement intersects an earlier panel")
        report = dict(scanner=src, fingerprints=signature(keys, offsets), placements=int(required),
                      panels=by_case(hits, offsets, sections))
        for label, expected, batches in archives(work):
            total = overlaps = 0
            for arrays, mask in batches:
                guard(work)
                idx = np.flatnonzero(scan(probes, *arrays, mask=mask) > 1)
                if len(idx):
                    if verify:
                        raise ValueError(f"Reserved placement intersects {label} archive")
                    scan(contacts, *(a[idx] for a in arrays), protect=True)
                    overlaps += len(idx)
                total += int(mask.sum())
            if total != expected:
                raise ValueError(f"Incomplete scan for {label}")
            for s in chunks:
                hits[s] |= query(contacts, keys[s])
            report[label] = dict(rows=total, contacts=overlaps, cumulative=by_case(hits, offsets, sections))
            print("Scanned", label, total, overlaps, flush=True)
    return report


def screen(work, out):
    """Save the binary keys locally so all selection logic can be replayed without a new scan."""
    guard(work)
    expanded = expand(work, candidates(out))
    report = audit(work, out, expanded)
    raw = out / "expanded.npz"
    if not raw.exists():
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            source = Path(tmp) / raw.name
            np.savez(source, keys=expanded[0], offsets=expanded[1])
            raw.hardlink_to(source)
    with np.load(raw, allow_pickle=False) as f:
        if signature(f["keys"], f["offsets"]) != report["fingerprints"]:
            raise ValueError("Different neighborhood cache")
    report.update(inputs={f: digest(out / f) for f in FILES}, selection=SCALE, manifest=MANIFEST)
    save(out / "screen.json", report)
