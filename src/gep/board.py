"""Board encoding for inference.

Everything is seen from the side to move: if black is to move, ranks are
mirrored (sq ^ 56) and colours swapped, so the model always plays "up the board".
Squares are indexed a1=0 .. h8=63.
"""

import chess

import numpy as np

PIECES = "PNBRQK"
OWN = {c: i + 1 for i, c in enumerate(PIECES)}  # 1..6
OPP = {c: i + 7 for i, c in enumerate(PIECES)}  # 7..12
N_PIECE = 13
N_CASTLE = 16
N_EP = 9


def encode_fen(fen: str):
    """Returns (pieces[64] uint8, castle int, ep int, flip bool)."""
    parts = fen.split()
    placement, stm, castling, ep = parts[0], parts[1], parts[2], parts[3]
    flip = stm == "b"
    board = np.zeros(64, dtype=np.uint8)
    rank = 7
    file = 0
    for ch in placement:
        if ch == "/":
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            white = ch.isupper()
            p = ch.upper()
            mine = white != flip
            sq = rank * 8 + file
            if flip:
                sq ^= 56
            board[sq] = OWN[p] if mine else OPP[p]
            file += 1
    c = 0
    if castling != "-":
        own_k, own_q, opp_k, opp_q = ("k", "q", "K", "Q") if flip else ("K", "Q", "k", "q")
        c = (own_k in castling) | (own_q in castling) << 1 | (opp_k in castling) << 2 | (opp_q in castling) << 3
    e = 0 if ep == "-" else ord(ep[0]) - ord("a") + 1
    return board, c, e, flip


def uci_to_idx(uci: str, flip: bool) -> int:
    f = (ord(uci[0]) - 97) + 8 * (ord(uci[1]) - 49)
    t = (ord(uci[2]) - 97) + 8 * (ord(uci[3]) - 49)
    if flip:
        f ^= 56
        t ^= 56
    return f * 64 + t


def encode_boards(boards: list[chess.Board]):
    enc = [encode_fen(b.fen()) for b in boards]
    pieces = np.stack([e[0] for e in enc]).astype(np.int32)
    aux = np.array([(e[1], e[2]) for e in enc], dtype=np.int32)
    return pieces, aux, [e[3] for e in enc]


def legal_moves(board: chess.Board, flip: bool):
    """(idx, move) pairs; under-promotions share the queen's from/to slot, so they are dropped."""
    out = []
    for mv in board.legal_moves:
        if mv.promotion and mv.promotion != chess.QUEEN:
            continue
        out.append((uci_to_idx(mv.uci(), flip), mv))
    return out


def predict(model, boards):
    """Score legal moves in the mover's coordinates and unpack into Pawn's 4096 slots."""
    import mlx.core as mx
    pieces, aux, flips = encode_boards(boards)
    # The shared legal_moves helper collapses promotions to queens, as for Pawn and David.
    ids = [[k for k, _ in legal_moves(b, flip)] for b, flip in zip(boards, flips, strict=True)]
    if any(not row or len(set(row)) != len(row) for row in ids):
        raise ValueError("No legal choice or duplicate move encoding")
    width = max(map(len, ids))
    moves = np.zeros((len(boards), width, 2), dtype=np.int32)
    legal = np.zeros((len(boards), width), dtype=bool)
    for i, row in enumerate(ids):
        moves[i, :len(row)] = [divmod(k, 64) for k in row]
        legal[i, :len(row)] = True
    scores, _, _ = model(mx.array(pieces), mx.array(aux), mx.array(moves), mx.array(legal))
    scores = np.asarray(scores.astype(mx.float32))
    if not np.isfinite(scores[legal]).all():
        raise ValueError("Non-finite legal move score")
    result = np.full((len(boards), 4096), -np.inf, dtype=np.float32)
    for i, row in enumerate(ids):
        result[i, row] = scores[i, :len(row)]
    return result, flips
