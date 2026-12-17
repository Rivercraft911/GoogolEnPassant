"""Partition self-play games by opening and remove later position overlaps."""

import random

import chess
import numpy as np

from gep.board import encode_fen


_SWAP_COLORS = np.array([0, *range(7, 13), *range(1, 7)], dtype=np.uint8)


def _placement(x):
    """Ignore rights and match both mover perspectives and both file orientations."""
    board = np.asarray(x, dtype=np.uint8).reshape(8, 8)
    other = _SWAP_COLORS[board[::-1]]
    return min(board.tobytes(), board[:, ::-1].tobytes(),
               other.tobytes(), other[:, ::-1].tobytes())


def _opening(game):
    n = game.get("opening_plies", 8)
    if not 0 <= n <= len(game["line"]):
        raise ValueError("Opening length outside game")
    board = chess.Board()
    for move in game["line"][:n]:
        board.push_uci(move)
    return _placement(encode_fen(board.fen())[0])


def split(games, *, seed=6001, holdout=8):
    """Reserve whole opening families from a training pool, preserving game order."""
    keyed = [(_opening(game), game) for game in games]
    families = sorted({key for key, _ in keyed})
    if not 0 < holdout < len(families):
        raise ValueError("Need at least one training and one development family")
    random.Random(seed).shuffle(families)
    held = set(families[:holdout])
    train, dev = [], []
    for key, game in keyed:
        (dev if key in held else train).append(game)
    report = dict(seed=seed, train_families=len(families) - holdout, dev_families=holdout,
                  train_games=len(train), dev_games=len(dev),
                  dev_keys=[key.hex() for key in sorted(held)])
    return train, dev, report


def disjoint_rows(train_batch, dev_batch):
    """Return a mask retaining only development placements absent from training."""
    seen = {_placement(x) for x in train_batch["x"]}
    return np.array([_placement(x) not in seen for x in dev_batch["x"]], dtype=bool)


def shuffled_outcomes(batch, seed):
    """Permute White's results across training games, then restore mover labels."""
    black = batch["ply"] % 2 == 1
    outcome = batch["outcome"]
    white = np.where(black, 2 - outcome, outcome)
    _, first, index = np.unique(batch["game"], return_index=True, return_inverse=True)
    results = white[first]
    if not np.array_equal(white, results[index]):
        raise ValueError("Inconsistent outcomes within a game")
    shuffled = np.random.default_rng(seed).permutation(results)[index]
    return np.where(black, 2 - shuffled, shuffled).astype(np.int32)
