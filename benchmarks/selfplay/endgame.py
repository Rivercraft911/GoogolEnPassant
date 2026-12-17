"""One decision per episode on the local V46 endgame records.

The player gets a position and legal UCI moves. It sees a reward only for
its own choice. The caller controls sampling and keeps the two splits apart.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import chess


@dataclass(frozen=True)
class Observation:
    fen: str
    actions: tuple[str, ...]


class EndgameChoice:
    """Contextual bandit with rewards in expected game points for the mover."""

    def __init__(self, path, *, sha256, seed):
        self._rows = []
        self._rng = random.Random(seed)
        self._order = []
        self._live = None
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for raw in stream:
                digest.update(raw)
                self._rows.append(json.loads(raw))
        if digest.hexdigest() != sha256 or not self._rows:
            raise ValueError("Expected a nonempty, verified endgame split")

    def __len__(self):
        return len(self._rows)

    def reset(self):
        """Sample without replacement until the split has been exhausted."""
        if self._live is not None:
            raise RuntimeError("Finish the current decision first")
        if not self._order:
            self._order = list(range(len(self)))
            self._rng.shuffle(self._order)
        row = self._rows[self._order.pop()]
        board = chess.Board(row["fen"])
        if (not board.is_valid() or len(board.piece_map()) != 4 or board.halfmove_clock
                or board.castling_rights or board.ep_square is not None):
            raise ValueError("Invalid four-piece starting position")
        moves = list(board.legal_moves)
        scores = row["actions"]
        values = set(scores.values())
        if (set(scores) != {m.uci() for m in moves} or any(m.promotion for m in moves)
                or not values <= {-2, 0, 2} or len(values) < 2 or max(values) != row["wdl"]):
            raise ValueError("Expected complete and consistent move outcomes")
        self._live = scores
        return Observation(row["fen"], tuple(m.uci() for m in moves))

    def step(self, uci):
        """Return 1 for a win, 0.5 for a draw or 0 for a loss. The episode ends."""
        if self._live is None:
            raise RuntimeError("Call reset before choosing a move")
        if uci not in self._live:
            raise ValueError("Illegal move")
        reward = (self._live[uci] + 2) / 4
        self._live = None
        return reward
