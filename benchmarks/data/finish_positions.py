"""Generate small, independent training and diagnostic samples for queen endgames."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import chess
import chess.syzygy
import numpy as np

from benchmarks.data.game_split import _placement
from benchmarks.data.rev2_cache import PROTECTED, check
from benchmarks.evaluation.conversion import _wdl
from gep.board import encode_fen, legal_moves
from gep.training.core import digest, save_json


def family(pieces):
    """Match colors and file reflection, plus all square symmetries without pawns."""
    p = np.asarray(pieces, np.uint8)
    if (p == 1).any() or (p == 7).any():
        return _placement(p)
    return min(_placement(np.rot90(p.reshape(8, 8), k)) for k in range(4))


def key(board):
    return family(encode_fen(board.fen())[0])


def protection(work):
    # Only placement masks and previous public development traces are consulted.
    blocked = set()
    for name, stamp in PROTECTED.items():
        with np.load(check(work / name, stamp), allow_pickle=False) as data:
            arr = data["x"]
            for pieces in arr[np.count_nonzero(arr, axis=1) <= 4]:
                blocked.add(family(pieces))
    traces = [work / f"v61/runs/select/blunder-{name}-6131/dev-late.json"
              for name in ("archive", "echo", "teacher")]
    traces.append(work / "v60/extra/blunder.json")
    for file in traces:
        raw = json.loads(file.read_text())
        for row in raw if isinstance(raw, list) else raw["rows"]:
            board = chess.Board(row["fen"])
            blocked.add(key(board))
            for move in row["line"]:
                board.push_uci(move)
                blocked.add(key(board))
    return blocked


def draw_board(rng, *, before, extra):
    """Sample an attacking side, favor exposed kings after promotion."""
    side = rng.choice(chess.COLORS)
    board = chess.Board.empty()
    board.turn = side
    board.fullmove_number = 1
    enemy_king = rng.randrange(64)
    if not before and rng.random() < .75:
        enemy_king = rng.choice(list(chess.SquareSet(chess.BB_CORNERS | chess.BB_RANK_1 |
                                                      chess.BB_RANK_8 | chess.BB_FILE_A | chess.BB_FILE_H)))
    board.set_piece_at(enemy_king, chess.Piece(chess.KING, not side))
    for piece, color in [(chess.KING, side), (chess.PAWN if before else chess.QUEEN, side),
                         *([(chess.BISHOP, side)] if extra else [])]:
        squares = list(chess.SquareSet(~board.occupied & chess.BB_ALL))
        if piece == chess.PAWN:
            ranks = (4, 5) if side else (2, 3)
            squares = [s for s in squares if chess.square_rank(s) in ranks]
        board.set_piece_at(rng.choice(squares), chess.Piece(piece, color))
    return board


def finish_labels(board, tb):
    """Mate now if possible. Otherwise keep the win on a position with a stalemate trap."""
    if not board.is_valid() or board.is_game_over() or _wdl(board, tb) != 2:
        return None
    wins, stale, mates = [], [], []
    for _, move in legal_moves(board, not board.turn):
        board.push(move)
        if board.is_checkmate():
            mates.append(move.uci())
        elif board.is_stalemate():
            stale.append(move.uci())
        elif _wdl(board, tb) == -2:
            wins.append(move.uci())
        board.pop()
    if mates:
        return dict(kind="mate", target=sorted(mates), stale=sorted(stale))
    if wins and stale:
        return dict(kind="trap", target=sorted(wins), stale=sorted(stale))
    return None


def collect(rng, tb, deny, *, before, per_group):
    strata = {(extra, tag): 0 for extra in (False, True) for tag in ((2, 0) if before else ("mate", "trap"))}
    rows = []
    for _ in range(per_group * 10000):
        open_material = sorted({extra for (extra, _), n in strata.items() if n < per_group})
        extra = rng.choice(open_material)
        board = draw_board(rng, before=before, extra=extra)
        if not board.is_valid() or board.is_game_over() or board.legal_moves.count() < 2:
            continue
        if before:
            tag = _wdl(board, tb)
            record = dict(wdl=tag)
        else:
            record = finish_labels(board, tb)
            if record is None:
                continue
            tag = record["kind"]
        if strata.get((extra, tag), per_group) >= per_group:
            continue
        ident = key(board)
        if ident in deny:
            continue
        deny.add(ident)
        rows.append(dict(fen=board.fen(), bishop=extra, **record))
        strata[extra, tag] += 1
        if len(rows) == 4 * per_group:
            return rows
    raise RuntimeError(f"Insufficient placements for strata {strata}")


def generate(work, out, *, count=128, diagnostic=32, seed=630417):
    if min(count, diagnostic) < 1 or out.exists():
        raise ValueError("Choose positive counts and a fresh output directory")
    deny = protection(work)
    rng = random.Random(seed)
    tables = work / "v46/tables"
    with chess.syzygy.open_tablebase(str(tables)) as tb:
        train = collect(rng, tb, deny, before=False, per_group=count)
        starts = collect(rng, tb, deny, before=True, per_group=diagnostic)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "data"
        staged.mkdir()
        save_json(staged / "train.json", train)
        save_json(staged / "starts.json", starts)
        save_json(staged / "manifest.json", dict(seed=seed, generator=digest(__file__),
                  train=digest(staged / "train.json"), starts=digest(staged / "starts.json"),
                  train_groups=count, diagnostic_groups=diagnostic, blocked_files=PROTECTED,
                  table_sha256={p.name: digest(p) for p in sorted(tables.glob("*.rtbw"))},
                  train_counts=dict(Counter(r["kind"] for r in train))))
        staged.rename(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--per-group", type=int, default=128)
    p.add_argument("--diagnostic-per-group", type=int, default=32)
    a = p.parse_args()
    generate(a.work, a.out, count=a.per_group, diagnostic=a.diagnostic_per_group)


if __name__ == "__main__":
    main()
