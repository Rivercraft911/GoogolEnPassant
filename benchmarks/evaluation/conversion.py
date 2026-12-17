"""Play out fresh endgames against a seeded Syzygy WDL opponent.

WDL assumes a fresh fifty-move clock and gives no preference to faster wins.
The referee uses the actual history and takes every available draw claim.
"""

from collections import Counter
import random

import chess


def _wdl(board, tablebase):
    score = tablebase.probe_wdl(board)
    if score not in (-2, -1, 0, 1, 2):
        raise ValueError("Invalid Syzygy WDL score")
    return 0 if abs(score) == 1 else score


def _reply(board, tablebase, seed):
    # Keep ties independent of the order and length of other games in the batch.
    moves = list(board.legal_moves)
    random.Random(f"{seed}|{board.fen()}").shuffle(moves)
    best = -3
    for move in moves:
        board.push(move)
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            score = -_wdl(board, tablebase)
        else:
            score = 0 if outcome.winner is None else 2
        board.pop()
        if score > best:
            best, reply = score, move
            if best == 2:
                break
    return reply


def evaluate(player, fens, tablebase, *, cap=200, seed=6001, records=None):
    """The player moves first at every root. Cap counts plies by both sides.

    A win must end in a player victory to count as converted. A draw is saved
    if the player finishes with at least a draw. Caps count toward neither.
    """
    if type(cap) is not int or cap < 1 or not fens:
        raise ValueError("Expected a positive ply cap and at least one start")
    live = []
    for fen in fens:
        if len(fen.split()) != 6:
            raise ValueError("Expected a full FEN with move counters")
        board = chess.Board(fen)
        if (not board.is_valid() or len(board.piece_map()) > 4 or board.castling_rights
                or board.halfmove_clock or board.outcome(claim_draw=True)):
            raise ValueError("Expected a live, fresh endgame with at most four pieces")
        start = _wdl(board, tablebase)
        if start not in (0, 2):
            raise ValueError("Expected a winning or drawn start")
        live.append((board, board.turn, start))

    # Keep the board objects in input order even as completed games drop out.
    starts = live
    start_wins = sum(start == 2 for _, _, start in live)
    wins = draws = losses = converted = saved = 0
    terminations = Counter()
    for ply in range(cap):
        if not live:
            break
        if ply % 2 == 0:
            moves = player([board.copy() for board, _, _ in live])
        else:
            moves = [_reply(board, tablebase, seed) for board, _, _ in live]
        remaining = []
        for (board, color, start), move in zip(live, moves, strict=True):
            if not isinstance(move, chess.Move) or move not in board.legal_moves:
                raise ValueError(f"Illegal move {move} at {board.fen()}")
            board.push(move)
            outcome = board.outcome(claim_draw=True)
            if outcome is None:
                remaining.append((board, color, start))
                continue
            terminations[outcome.termination.name.lower()] += 1
            if outcome.winner is None:
                draws += 1
            elif outcome.winner == color:
                wins += 1
            else:
                losses += 1
            converted += start == 2 and outcome.winner == color
            saved += start == 0 and outcome.winner in (None, color)
        live = remaining

    if records is not None:
        for fen, (board, color, start) in zip(fens, starts, strict=True):
            end = board.outcome(claim_draw=True)
            records.append(dict(fen=fen, wdl=start, line=[m.uci() for m in board.move_stack],
                                result=end.result() if end else "*",
                                reason=end.termination.name if end else "PLY_LIMIT"))
    return dict(games=len(fens), cap=cap, seed=seed, start_wins=start_wins,
                start_draws=len(fens) - start_wins, wins_converted=converted,
                draws_saved=saved, wins=wins, draws=draws, losses=losses,
                incomplete=len(live), terminations=dict(terminations))
