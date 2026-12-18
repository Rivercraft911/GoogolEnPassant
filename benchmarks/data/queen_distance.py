"""Exact KQvK plies to mate with shortest attack and longest legal defense."""
import chess
import numpy as np


def orbits():
    """Map all ordered king, queen, king placements to square-symmetry orbits."""
    rank, file = np.divmod(np.arange(64), 8)
    a, q, b = np.indices((64, 64, 64), dtype=np.int32)
    best = np.full(a.shape, 64**3, np.int32)
    for r, f in ((rank, file), (file, rank)):
        for rr in (r, 7-r):
            for ff in (f, 7-f):
                t = 8*rr + ff
                best = np.minimum(best, (64*t[a] + t[q])*64 + t[b])
    reps, index = np.unique(best, return_inverse=True)
    return reps, index.reshape(-1).astype(np.int32)


def board_at(raw, attacking):
    qk, bk = divmod(int(raw), 64)
    wk, q = divmod(qk, 64)
    if len({wk, q, bk}) != 3:
        return None
    board = chess.Board.empty()
    board.turn = bool(attacking)
    for square, piece in ((wk, "K"), (q, "Q"), (bk, "k")):
        board.set_piece_at(square, chess.Piece.from_symbol(piece))
    return board if board.is_valid() else None


def state(board, index):
    queens = board.queens
    if not queens or queens & (queens-1) or board.occupied.bit_count() != 3:
        raise ValueError("Expected two kings and one queen")
    q = chess.msb(queens)
    side = board.color_at(q)
    raw = (board.king(side)*64 + q)*64 + board.king(not side)
    return 2*int(index[raw]) + int(board.turn == side)


def solve(tb, stop):
    reps, index = orbits()
    n = 2*len(reps)
    # Sentinel n is the terminal draw after the defender captures the queen.
    targets = np.full((n, 36), n, np.int32)
    legal = np.zeros(targets.shape, bool)
    distance = np.full(n+1, -1, np.int16)
    expected_win = np.zeros(n, bool)
    valid = np.zeros(n, bool)
    for k, raw in enumerate(reps):
        if k % 512 == 0:
            stop()
        for attack in (0, 1):
            board = board_at(raw, attack)
            if board is None:
                continue
            s = 2*k + attack
            valid[s] = True
            expected_win[s] = tb.probe_wdl(board) == (2 if attack else -2)
            if board.is_checkmate():
                distance[s] = 0
            for j, move in enumerate(board.legal_moves):
                legal[s, j] = True
                board.push(move)
                if board.queens:
                    targets[s, j] = state(board, index)
                board.pop()
    attackers = np.arange(n) % 2 == 1
    live = legal.any(1)
    for ply in range(1, n + 1):
        stop()
        solved = distance[targets] >= 0
        can_force = np.where(attackers, np.any(legal & solved, axis=1),
                             np.all(~legal | solved, axis=1))
        new = np.flatnonzero(live & can_force & (distance[:n] < 0))
        if not len(new):
            break
        distance[new] = ply
    if not np.array_equal(distance[:n] >= 0, expected_win):
        raise RuntimeError("Retrograde solution disagrees with independent Syzygy WDL")
    child = distance[targets]
    lo = np.where(legal & (child >= 0), child, n).min(1)
    hi = np.where(legal, child, -1).max(1)
    positive = distance[:n] > 0
    best = np.where(attackers, lo, hi)
    if not np.array_equal(distance[:n][positive], 1 + best[positive]):
        raise RuntimeError("Incorrect mate-distance recurrence")
    return index, distance[:n], dict(legal_states=int(valid.sum()), won_states=int(expected_win.sum()),
                                     max_plies=int(distance.max()), checkmates=int((distance == 0).sum()))


def labels(board, index, distance):
    if distance[state(board, index)] <= 0:
        return None
    moves = {}
    stale = False
    for move in list(board.legal_moves):
        board.push(move)
        moves[move.uci()] = int(distance[state(board, index)]) if board.queens else -1
        stale |= board.is_stalemate()
        board.pop()
    wins = sorted(m for m, d in moves.items() if d >= 0)
    shortest = int(distance[state(board, index)]) - 1
    optimal = sorted(m for m in wins if moves[m] == shortest)
    if not optimal:
        raise RuntimeError("Missing known shortest-mate move for attacker")
    return dict(distance=shortest+1, winning=wins, optimal=optimal, stale=stale)
