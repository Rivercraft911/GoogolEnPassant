"""Cache public ChessBench board preparation and move grading across checkpoints.

Only board inputs are passed to a player. Legal choices use the same ordering,
batch widths and queen-only promotion convention as gep.evaluation.puzzles.score. Store
the small digest pins outside the cache in a directory you control.
"""
from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import chess
import numpy as np

from gep import board
from gep.evaluation import puzzles

VERSION = 1
WRONG, RIGHT, EARLY_MATE = 0, 1, 2


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _status(position, move, target, last):
    if move == target:
        return RIGHT
    position.push(move)
    try:
        if position.is_checkmate():
            return RIGHT if last else EARLY_MATE
        return WRONG
    finally:
        position.pop()


@dataclass(frozen=True)
class PuzzleCache:
    pieces: np.ndarray
    aux: np.ndarray
    moves: np.ndarray
    count: np.ndarray
    status: np.ndarray
    starts: np.ndarray
    names: np.ndarray

    def grade(self, choices, *, return_solved=False):
        """Grade one local legal-slot index per solver turn, in CSV order."""
        idx = np.asarray(choices)
        if (idx.shape != self.count.shape or idx.dtype.kind not in "iu"
                or (idx < 0).any() or (idx >= self.count).any()):
            raise ValueError("Expected one legal slot per decision")
        status = self.status[np.arange(len(idx)), idx]
        early = np.flatnonzero(status == EARLY_MATE)
        if early.size:
            line = np.searchsorted(self.starts, early[0], side="right") - 1
            raise ValueError(f"Unexpected early mate in {self.names[line]}")
        hit = status == RIGHT
        solved = np.logical_and.reduceat(hit, self.starts)
        result = dict(total=len(self.starts), solved=int(solved.sum()),
                      first=int(hit[self.starts].sum()), decisions=len(idx))
        if return_solved:
            result["solved_flags"] = solved.tolist()
        return result

    def score(self, player, batch=128, *, return_solved=False):
        """Run only the model, masking padding before resolving ties by slot."""
        import mlx.core as mx
        if batch < 1:
            raise ValueError("Expected a positive batch size")
        choices = np.empty(len(self.count), dtype=np.int32)
        for start in range(0, len(choices), batch):
            rows = slice(start, start + batch)
            width = int(self.count[rows].max())
            legal = np.arange(width) < self.count[rows, None]
            logits, _, _ = player(mx.array(self.pieces[rows], dtype=mx.int32),
                                  mx.array(self.aux[rows], dtype=mx.int32),
                                  mx.array(self.moves[rows, :width], dtype=mx.int32),
                                  mx.array(legal))
            scores = np.asarray(logits.astype(mx.float32))
            if scores.shape != legal.shape or not np.isfinite(scores[legal]).all():
                raise ValueError("Invalid legal move scores")
            choices[rows] = np.where(legal, scores, -np.inf).argmax(axis=1)
        return self.grade(choices, return_solved=return_solved)


def prepare(lines):
    """Compute the grader's response to each legal choice once per puzzle set."""
    if not lines:
        raise ValueError("Expected a nonempty set of puzzles")
    starts, pieces, aux, moves, status = [], [], [], [], []
    for _, position, target, first, last in puzzles._decisions(lines):
        if first:
            starts.append(len(moves))
        x, castle, ep, flip = board.encode_fen(position.fen())
        row = board.legal_moves(position, flip)
        if not row or len({key for key, _ in row}) != len(row):
            raise ValueError("No legal choice or duplicate move encoding")
        pieces.append(x)
        aux.append((castle, ep))
        moves.append([divmod(key, 64) for key, _ in row])
        status.append([_status(position, move, target, last) for _, move in row])
    count = np.asarray(list(map(len, moves)), dtype=np.int32)
    shape = (len(moves), int(count.max()))
    slots = np.zeros((*shape, 2), dtype=np.uint8)
    labels = np.zeros(shape, dtype=np.uint8)
    for i, (row, flags) in enumerate(zip(moves, status, strict=True)):
        slots[i, :len(row)] = row
        labels[i, :len(row)] = flags
    names = np.asarray([p.get("PuzzleId", str(i)) for i, p in enumerate(lines)], dtype=str)
    return PuzzleCache(np.stack(pieces), np.asarray(aux, dtype=np.uint8), slots, count,
                       labels, np.asarray(starts, dtype=np.int32), names)


def _publish(path, payload):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            file.write(payload)
            file.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def load_puzzle_cache(path, cache_dir, pins_dir, *, expected_sha256=None):
    """Build or reuse a cache pinned to the CSV, Python chess and grader code.

    Supply the published file digest for named benchmark comparisons. Only a
    fresh build may establish trust in a cache file missing its separate pin.
    """
    cache, pins = Path(cache_dir).resolve(), Path(pins_dir).resolve()
    if pins.is_relative_to(cache):
        raise ValueError("Keep trusted pins outside the puzzle cache")
    source = _digest(path)
    if expected_sha256 is not None and source != expected_sha256:
        raise ValueError("Puzzle CSV digest mismatch")
    versions = (str(VERSION), source, chess.__version__, _digest(chess.__file__),
                _digest(board.__file__), _digest(puzzles.__file__), _digest(__file__))
    key = hashlib.sha256("\n".join(versions).encode()).hexdigest()
    file, pin = cache / f"{key}.npz", pins / f"{key}.sha256"
    if pin.is_file() and file.is_file():
        payload = file.read_bytes()
        if hashlib.sha256(payload).hexdigest() != pin.read_text(encoding="ascii").strip():
            raise ValueError("Puzzle cache digest mismatch")
        with np.load(BytesIO(payload), allow_pickle=False) as arrays:
            return PuzzleCache(**dict(arrays))
    panel = prepare(puzzles.read_puzzles(path))
    if source != _digest(path):
        raise ValueError("Puzzle CSV changed while preparing the cache")
    result = BytesIO()
    np.savez_compressed(result, **vars(panel))
    payload = result.getvalue()
    cache.mkdir(parents=True, exist_ok=True)
    pins.mkdir(parents=True, exist_ok=True, mode=0o700)
    _publish(file, payload)
    _publish(pin, hashlib.sha256(payload).hexdigest().encode("ascii"))
    return panel
