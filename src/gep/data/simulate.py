"""Create separate rule-verified supervision for a training shard."""
import argparse
import hashlib
import multiprocessing as mp
from pathlib import Path

import chess
import numpy as np

from ..board import encode_fen
from .prepare import WIDTH, validate_inputs


def label(position):
    fen, expected, *encoded = position
    fen = fen.decode() if isinstance(fen, bytes) else str(fen)
    if len(fen.split()) not in (4, 6):
        raise ValueError("Incomplete FEN")
    board = chess.Board(fen)
    if not board.is_valid() or board.is_game_over():
        raise ValueError("Invalid or terminal board")
    if encoded:
        pieces, aux = encoded
        x, castle, ep, _ = encode_fen(board.fen())
        if not np.array_equal(x, pieces) or not np.array_equal(aux, [castle, ep]):
            raise ValueError("FEN does not match board inputs")
    flip = 0 if board.turn else 56
    moves = list(board.legal_moves)
    actual = [[m.from_square ^ flip, m.to_square ^ flip] for m in moves]
    if actual != expected.tolist() or any(m.promotion for m in moves):
        raise ValueError("Mismatch in move encoding or legal order")
    check, win, bad = np.zeros((3, WIDTH), bool)
    for j, move in enumerate(moves):
        board.push(move)
        check[j] = board.is_check()
        win[j] = check[j] and board.is_checkmate()
        if board.is_seventyfive_moves():
            board.pop()
            continue
        for reply in board.legal_moves:
            board.push(reply)
            mate = board.is_checkmate()
            board.pop()
            if mate:
                bad[j] = True
                break
        board.pop()
    return check, win, bad


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Use at least one worker")
    if args.output.exists():
        parser.error("Use a new output file")
    with args.data.open("rb") as source:
        source_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        with np.load(source, allow_pickle=False) as d:
            fens, moves, count = d["fen"], d["m"], d["count"]
            pieces, aux = d["x"], d["aux"]
    validate_inputs(pieces, aux, moves, count)
    if fens.shape != count.shape or fens.dtype.kind not in "SU":
        raise ValueError("Expected a FEN string for each board")
    values = np.empty((len(count), 3, WIDTH), bool)
    tasks = ((f, m[:n], x, a) for f, m, n, x, a in zip(fens, moves, count, pieces, aux))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for j, labels in enumerate(pool.imap(label, tasks, chunksize=64)):
            values[j] = labels
    check, win, bad = values.transpose(1, 0, 2)
    use = bad.any(1) & (bad.sum(1) < count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez(stream, check=check, bad=bad, win=win, use=use, source_sha256=source_sha256)
    print(f"{len(count):,} boards, {win.sum():,} mating choices, {use.sum():,} mixed boards")


if __name__ == "__main__":
    main()
