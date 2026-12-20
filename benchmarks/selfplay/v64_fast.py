"""Exact CPU shortcuts for standard-chess batches and draw claims in development games."""

import chess
import numpy as np


class Claims:
    """Keep a conservative screen for a possible threefold claim, including by next move.

    Call push for every ply. The input board is a single live standard game.
    When there has been no duplicate occupancy and turn since the last pawn
    move or capture, no position could already have appeared twice. Ignore
    castling, pieces and en passant in the screen. False positives simply run
    the regular rules. Python-chess still handles *all* actual terminations.
    """

    def __init__(self, board):
        if type(board) is not chess.Board or board.chess960:
            raise ValueError("Standard chess only")
        self.board = board
        self.seen = set()
        self.repeat = False
        history = board.copy(stack=board.halfmove_clock) if board.halfmove_clock else None
        self._add(board)
        if history:
            while history.move_stack and not self.repeat:
                history.pop()
                self._add(history)

    def _add(self, board):
        key = board.occupied, board.turn
        if key in self.seen:
            self.repeat = True
        self.seen.add(key)

    def push(self, move):
        board = self.board
        board.push(move)
        if board.halfmove_clock == 0:
            self.seen.clear()
            self.repeat = False
        self._add(board)
        return board.outcome(claim_draw=self.repeat or board.halfmove_clock >= 99)


def inputs(boards):
    """Encode once, retaining the original legal order, including a single queen promotion."""
    if not boards:
        raise ValueError("Empty policy batch")
    x = np.zeros((len(boards), 64), np.int32)
    aux = np.zeros((len(boards), 2), np.int32)
    rows = []
    for i, b in enumerate(boards):
        if type(b) is not chess.Board or b.chess960:
            raise ValueError("Standard chess only")
        shift = 0 if b.turn else 56
        for offset, side in ((0, b.turn), (6, not b.turn)):
            occupied = b.occupied_co[side]
            for p, mask in enumerate((b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings), 1):
                for sq in chess.scan_forward(mask & occupied):
                    x[i, sq ^ shift] = p + offset
        c = b.clean_castling_rights()
        if c:
            aux[i, 0] = sum((1 << j) for j, corner in enumerate((7, 0, 63, 56))
                            if c & (1 << (corner ^ shift)))
        if b.ep_square is not None and b.has_legal_en_passant():
            aux[i, 1] = 1 + chess.square_file(b.ep_square)
        row = [(((mv.from_square ^ shift) << 6) | (mv.to_square ^ shift), mv)
               for mv in b.generate_legal_moves() if mv.promotion in (None, chess.QUEEN)]
        if not row or len({idx for idx, _ in row}) != len(row):
            raise ValueError("No legal move or duplicate move")
        rows.append(row)
    counts = np.array(list(map(len, rows)))
    m = np.zeros((len(rows), counts.max(), 2), dtype=np.int32)
    for i, row in enumerate(rows):
        m[i, :len(row)] = [divmod(idx, 64) for idx, _ in row]
    legal = np.arange(m.shape[1]) < counts[:, None]
    return dict(x=x, aux=aux, m=m, legal=legal), rows


def choices(model, boards):
    """Avoid scoring 4,096 slots and generating the same legal moves twice."""
    import mlx.core as mx
    data, rows = inputs(boards)
    scores, _, _ = model(*(mx.array(data[key]) for key in ("x", "aux", "m", "legal")))
    scores = np.asarray(scores.astype(mx.float32))
    valid = data["legal"]
    if scores.shape != valid.shape or not np.isfinite(scores[valid]).all():
        raise ValueError("Invalid legal scores")
    best = np.where(valid, scores, -np.inf).argmax(axis=1)
    return [row[j][1] for j, row in zip(best, rows, strict=True)]
