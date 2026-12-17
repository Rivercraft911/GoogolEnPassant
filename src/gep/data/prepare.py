"""Prepare supervised positions or independent, label-free peer inputs."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import chess
import numpy as np

from ..board import N_CASTLE, N_EP, N_PIECE, encode_fen

WIDTH = 80
FIELDS = [
    ("x", "u1", (64,)),
    ("aux", "u1", (2,)),
    ("count", "u1"),
    ("m", "u1", (WIDTH, 2)),
    ("fen", "S105"),
]


def family(x, castle):
    """Ignore clocks and en passant. Reflect files only without castling rights."""
    placement = x.tobytes()
    if not castle:
        placement = min(placement, x.reshape(8, 8)[:, ::-1].tobytes())
    return placement + bytes((int(castle),))


def validate_boards(x, aux):
    if x.ndim != 2 or not len(x) or x.shape[1] != 64 or aux.shape != (len(x), 2):
        raise ValueError("Unexpected board dimensions")
    if x.dtype != np.uint8 or aux.dtype != np.uint8:
        raise ValueError("Expected uint8 boards and auxiliary fields")
    if x.max() >= N_PIECE or aux[:, 0].max() >= N_CASTLE or aux[:, 1].max() >= N_EP:
        raise ValueError("Invalid piece, castling or en passant index")
    if any(((x == king).sum(1) != 1).any() for king in (6, 12)):
        raise ValueError("Each board needs one king of each color")


def _enough_promotions(pawns, knights, dark, light, rooks, queens, maximum=max):
    # A bishop never changes square color, so two on one color need a promotion.
    needed = (maximum(knights - 2, 0) + maximum(dark - 1, 0) + maximum(light - 1, 0)
              + maximum(rooks - 2, 0) + maximum(queens - 1, 0))
    return needed <= 8 - pawns


def _possible_material(board):
    for side in board.occupied_co:
        bishops = board.bishops & side
        if not _enough_promotions(
            (board.pawns & side).bit_count(), (board.knights & side).bit_count(),
            (bishops & chess.BB_DARK_SQUARES).bit_count(), (bishops & chess.BB_LIGHT_SQUARES).bit_count(),
            (board.rooks & side).bit_count(), (board.queens & side).bit_count(),
        ):
            return False
    return True


def material_mask(x):
    """Screen encoded boards for impossible promotion counts, a necessary condition for reachability."""
    if x.ndim != 2 or x.shape[1] != 64 or x.dtype != np.uint8:
        raise ValueError("Expected uint8 boards with 64 squares")
    dark = np.array([bool(chess.BB_DARK_SQUARES & square) for square in chess.BB_SQUARES])
    keep = np.ones(len(x), dtype=bool)
    for offset in (0, 6):
        pawns, knights, bishops, rooks, queens = (
            (x == offset + piece).sum(axis=1, dtype=np.int16) for piece in range(1, 6)
        )
        on_dark = ((x == offset + chess.BISHOP) & dark).sum(axis=1, dtype=np.int16)
        keep &= _enough_promotions(pawns, knights, on_dark, bishops - on_dark, rooks, queens, np.maximum)
    return keep


def validate_inputs(x, aux, moves, count, *, minimum=1, seen=None):
    """Check archive structure and candidate indices before model indexing."""
    validate_boards(x, aux)
    if moves.shape != (len(x), WIDTH, 2) or count.shape != (len(x),):
        raise ValueError("Unexpected legal move dimensions")
    if moves.dtype != np.uint8 or count.dtype != np.uint8:
        raise ValueError("Expected uint8 moves and counts")
    if count.min() < minimum or count.max() > WIDTH or moves.max() >= 64:
        raise ValueError("Invalid count or move index")
    legal = np.arange(WIDTH) < count[:, None]
    # Bound temporary arrays on large shards.
    for start in range(0, len(x), 8192):
        rows = slice(start, start + 8192)
        active = legal[rows]
        src, dst = moves[rows].transpose(2, 0, 1)
        own = np.take_along_axis(x[rows], src, axis=1)
        target = np.take_along_axis(x[rows], dst, axis=1)
        invalid = (own == 0) | (own > 6) | ((target > 0) & (target <= 6)) | (target == 12)
        if (active & invalid).any() or moves[rows][~active].any():
            raise ValueError("Invalid source piece, target or nonzero move padding")
        ids = np.sort(src.astype(np.uint16) * 64 + dst, axis=1)
        if ((ids[:, 1:] == ids[:, :-1]) & (ids[:, 1:] != 0)).any():
            raise ValueError("Repeated legal move")
    if seen is None:
        seen = set()
    for board, castle in zip(x, aux[:, 0]):
        key = family(board, castle)
        if key in seen:
            raise ValueError("Repeated or excluded position family")
        seen.add(key)
    return legal


def exclusions(paths):
    blocked = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            x, aux = archive["x"], archive["aux"]
            validate_boards(x, aux)
            blocked.update(family(row, c) for row, c in zip(x, aux[:, 0]))
    return blocked


def scores(board, moves, pvs):
    """Align up to five principal variations with legal moves in board order."""
    result = np.full(WIDTH, -1, np.float32)
    for pv in pvs[:5]:
        line = pv["line"].split()
        move = board.parse_uci(line[0])
        i = moves.index(move)
        if result[i] >= 0:
            raise ValueError("Repeated root move")
        if len(line) > 1:
            child = board.copy(stack=False)
            child.push(move)
            if not child.parse_uci(line[1]):
                raise ValueError("Null reply")
        if "mate" in pv:
            if "cp" in pv or type(pv["mate"]) is not int or not pv["mate"]:
                raise ValueError("Invalid mate distance")
            white = float(pv["mate"] > 0)
        else:
            cp = pv["cp"]
            if type(cp) not in (int, float) or not math.isfinite(cp):
                raise ValueError("Invalid centipawn score")
            white = 1 / (1 + math.exp(-0.00368208 * cp))
        result[i] = white if board.turn else 1 - white
    if not np.isfinite(result).all() or result.max() < 0:
        raise ValueError("Missing or invalid scores")
    return result


def parse(line, supervised):
    if supervised:
        obj = json.loads(line)
        fen = obj["fen"]
        ev = max(obj["evals"], key=lambda e: (e["depth"], len(e["pvs"]), e.get("knodes", 0)))
        if type(ev["depth"]) is not int or type(ev.get("knodes", 0)) is not int:
            return "malformed"
        if ev["depth"] < 18 or ev.get("knodes", 0) < 250:
            return "low_search"
    else:
        fen = line.strip()

    if len(fen.split()) not in (4, 6) or len(fen) > 105:
        return "invalid"
    board = chess.Board(fen)
    if not board.is_valid():
        return "invalid"
    if not _possible_material(board):
        return "impossible_material"
    if board.is_insufficient_material() or board.is_seventyfive_moves():
        return "terminal"
    if supervised and not (board.pawns | board.knights | board.bishops | board.queens):
        if chess.popcount(board.rooks) <= 2:
            return "rook_exercise"

    legal = list(board.legal_moves)
    minimum = 2 if supervised else 1
    if not minimum <= len(legal) <= WIDTH or any(m.promotion for m in legal):
        return "out_of_scope"

    x, castle, ep, flip = encode_fen(board.fen())
    mask = 56 if flip else 0
    moves = np.zeros((WIDTH, 2), np.uint8)
    moves[:len(legal)] = [(m.from_square ^ mask, m.to_square ^ mask) for m in legal]
    row = (x, (castle, ep), len(legal), moves, fen.encode("ascii"))
    if supervised:
        return (*row, scores(board, legal, ev["pvs"]))
    return row


def build(lines, *, supervised, exclude=(), limit=None):
    seen = exclusions(exclude)
    stats = Counter()

    def rows():
        for line in lines:
            try:
                row = parse(line, supervised)
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError):
                stats["malformed"] += 1
                continue
            if isinstance(row, str):
                stats[row] += 1
                continue
            key = family(row[0], row[1][0])
            if key in seen:
                stats["excluded_or_duplicate"] += 1
                continue
            seen.add(key)
            stats["kept"] += 1
            yield row
            if stats["kept"] == limit:
                break

    fields = FIELDS + ([("score", "f4", (WIDTH,))] if supervised else [])
    records = np.fromiter(rows(), dtype=fields)
    return {name: records[name] for name in records.dtype.names}, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("supervised", "peer"))
    parser.add_argument("source", type=Path, help="Plain Lichess JSONL or peer FENs, one per line")
    parser.add_argument("output", type=Path, help="New .npz archive")
    parser.add_argument("--exclude", type=Path, action="append", default=[],
                        help="Block board families from this archive (repeatable)")
    parser.add_argument("--limit", type=int, help="Stop after this many accepted boards")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("Choose a new .npz output path")
    with args.source.open(encoding="utf-8") as lines:
        data, stats = build(lines, supervised=args.mode == "supervised",
                            exclude=args.exclude, limit=args.limit)
    if not stats["kept"]:
        parser.error(f"No eligible positions. Counts {dict(stats)}")
    with args.output.open("xb") as target:
        np.savez(target, **data)
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
