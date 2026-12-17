"""Encode full legal move lists and replay completed standard chess games."""
import chess
import numpy as np

from gep.board import encode_boards


def _history(board):
    clock = min(board.halfmove_clock, 100) / 100
    prior = 2 if board.is_repetition(3) else int(board.is_repetition(2))
    return clock, prior / 2


def _encode(boards, history):
    if not boards:
        raise ValueError("Expected at least one board")
    x, aux, flips = encode_boards(boards)
    rows = [list(board.legal_moves) for board in boards]
    width = max(map(len, rows))
    m = np.zeros((len(rows), width, 3), dtype=np.int32)
    legal = np.zeros((len(rows), width), dtype=bool)
    for i, (moves, flip) in enumerate(zip(rows, flips, strict=True)):
        mask = 56 if flip else 0
        for j, move in enumerate(moves):
            m[i, j] = move.from_square ^ mask, move.to_square ^ mask, move.promotion or 0
        legal[i, :len(moves)] = True
    return dict(x=x, aux=aux, m=m, legal=legal, history=np.asarray(history, dtype=np.float32)), rows


def encode(boards: list[chess.Board]):
    """Return mover-relative features and unpadded, slot-aligned moves in board coordinates."""
    return _encode(boards, [_history(board) for board in boards])


def pack(games: list[dict]):
    """Keep each decision after the opening, with mover outcomes 0 loss, 1 draw, 2 win."""
    boards, history, played = [], [], []
    game_ids, plies, outcomes = [], [], []
    for index, game in enumerate(games):
        line = game.get("line")
        opening = game.get("opening_plies", 8)
        if not isinstance(line, list) or type(opening) is not int or not 0 <= opening < len(line):
            raise ValueError(f"Game {index} needs a line with post-opening decisions")
        board = chess.Board()
        start = len(boards)
        for ply, uci in enumerate(line):
            if board.outcome(claim_draw=True):
                raise ValueError(f"Game {index} continued past termination at ply {ply}")
            try:
                move = chess.Move.from_uci(uci)
                if not board.is_legal(move):
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Game {index} illegal move at ply {ply}: {uci!r}") from exc
            if ply >= opening:
                # Read repetition before dropping the stack to keep storage linear.
                history.append(_history(board))
                boards.append(board.copy(stack=False))
                played.append(move)
                game_ids.append(index)
                plies.append(ply)
            board.push(move)
        end = board.outcome(claim_draw=True)
        if end is None:
            raise ValueError(f"Game {index} is incomplete")
        if end.result() != game.get("result"):
            raise ValueError(f"Game {index} result disagrees with {end.result()}")
        for position in boards[start:]:
            outcomes.append(1 if end.winner is None else 2 * int(end.winner == position.turn))

    data, rows = _encode(boards, history)
    actions = [moves.index(move) for moves, move in zip(rows, played, strict=True)]
    data.update(action=np.asarray(actions, dtype=np.int32), outcome=np.asarray(outcomes, dtype=np.int32),
                game=np.asarray(game_ids, dtype=np.int32), ply=np.asarray(plies, dtype=np.int32))
    return data
