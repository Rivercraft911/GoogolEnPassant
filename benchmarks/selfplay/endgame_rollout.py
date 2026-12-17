"""Keep the starting win or draw against replies that preserve tablebase WDL.

Pass an EndgameChoice for one split and an open Syzygy table's probe_wdl.
Each probe assumes a fresh fifty-move clock. The board retains its actual
history for automatic endings and deterministic reply selection.
"""

import hashlib

import chess

from .endgame import EndgameChoice, Observation


class EndgameRollout:
    """A bounded episode with a binary reward only at the end."""

    def __init__(self, roots: EndgameChoice, probe_wdl, *, turns=6, reply_seed=4901):
        # Stay below automatic repetition and 75-move draws from a fresh root.
        if type(turns) is not int or not 1 <= turns <= 6:
            raise ValueError("Expected one to six solver turns")
        self._roots = roots
        self._probe = probe_wdl
        self._turns = turns
        self._seed = reply_seed
        self._board = None
        self.reason = self.reply = None

    def _wdl(self, board):
        value = self._probe(board)
        if value not in (-2, -1, 0, 1, 2):
            raise ValueError("Expected a Syzygy WDL score")
        return 0 if abs(value) == 1 else value

    def reset(self) -> Observation:
        if self._board is not None:
            raise RuntimeError("Finish the current episode first")
        obs = self._roots.reset()
        board = chess.Board(obs.fen)
        self._target = self._wdl(board)
        if self._target not in (0, 2):
            raise ValueError("Expected a drawn or winning start")
        self._board = board
        self._turn = 0
        self.reason = self.reply = None
        return obs

    def _respond(self, board):
        # The solver preserved WDL. Among all legal replies take the first
        # that does the same, including captures and underpromotions.
        prefix = f"{self._seed}|{board.fen()}|"

        def rank(move):
            return hashlib.sha256((prefix + move.uci()).encode()).digest()

        for move in sorted(board.legal_moves, key=rank):
            board.push(move)
            if self._wdl(board) == self._target:
                return move.uci()
            board.pop()
        raise ValueError("No reply preserves the tablebase result")

    @staticmethod
    def _terminal(board, wdl):
        outcome = board.outcome(claim_draw=False)
        if outcome is None:
            return False
        actual = 0 if outcome.winner is None else (2 if outcome.winner == board.turn else -2)
        if actual != wdl:
            raise ValueError("Terminal outcome disagrees with the tablebase")
        return True

    def step(self, uci: str) -> tuple[Observation | None, float | None]:
        """Return the next decision or a final reward for keeping the result.

        On return, reply holds this step's opponent move if any. A terminal
        step sets reason to drop, terminal or horizon.
        """
        if self._board is None:
            raise RuntimeError("Call reset before choosing a move")
        board = self._board.copy()
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError("Illegal move")
        board.push(move)
        result = -self._wdl(board)
        if result > self._target:
            raise ValueError("Move exceeds the root tablebase result")
        terminal = self._terminal(board, -result)
        reply = reason = None
        if result < self._target:
            reason = "drop"
        elif terminal:
            reason = "terminal"
        elif self._turn + 1 == self._turns:
            reason = "horizon"
        else:
            reply = self._respond(board)
            if self._terminal(board, self._target):
                reason = "terminal"

        if self._turn == 0 and self._roots.step(uci) != (result + 2) / 4:
            self._board = None
            raise ValueError("First move disagrees with the verified split")
        self._turn += 1
        self.reason, self.reply = reason, reply
        if reason is not None:
            self._board = None
            return None, float(reason != "drop")
        self._board = board
        return Observation(board.fen(), tuple(m.uci() for m in board.legal_moves)), None
