"""Full-line ChessBench results by fixed rating band and released Pawn outcome."""
import csv
from pathlib import Path

import numpy as np


def read_reference(path, puzzles):
    """Align the released Pawn results by ID, independently of CSV row order."""
    flags = {}
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["PuzzleId", "solved"]:
            raise ValueError("Reference header must be PuzzleId,solved")
        for row in reader:
            key = row["PuzzleId"]
            if not key or key in flags or row["solved"] not in ("0", "1") or None in row:
                raise ValueError("Expected unique puzzle IDs with binary solved flags")
            flags[key] = row["solved"] == "1"
    ids = [p["PuzzleId"] for p in puzzles]
    if len(ids) != len(flags) or set(ids) != flags.keys():
        raise ValueError("Puzzle IDs differ from the reference")
    if len(ids) != 10_000 or sum(flags.values()) != 7_464:
        raise ValueError("Expected the released Pawn reference with 7464 of 10000 solves")
    return np.array([flags[key] for key in ids], dtype=bool)


def summarize(puzzles, solved, released=None):
    """Pool all puzzles in bands where released Pawn solved strictly less than 70%."""
    rating = np.array([int(p["Rating"]) for p in puzzles])
    solved = np.asarray(solved, dtype=bool)
    if solved.shape != rating.shape or not len(rating) or (rating < 0).any():
        raise ValueError("Expected one result and a nonnegative rating for each puzzle")
    if released is not None:
        released = np.asarray(released, dtype=bool)
        if released.shape != solved.shape:
            raise ValueError("Reference length mismatch")

    def counts(mask):
        n = int(mask.sum())
        hits = int(solved[mask].sum())
        target = (95 * n + 99) // 100
        result = dict(total=n, solved=hits, accuracy=hits / n if n else None,
                      target=target, needed=max(0, target - hits))
        if released is not None:
            old = int(released[mask].sum())
            kept = int((mask & released & solved).sum())
            result.update(released_solved=old, released_missed=n - old,
                          released_accuracy=old / n if n else None,
                          gained=hits - kept, lost=old - kept, retained=kept)
        return result

    result = counts(np.ones_like(solved))
    bands = result["bands"] = {}
    weak = np.zeros_like(solved)
    for lo in (0, 1200, 1600, 2000, 2400, 2800):
        hi = 1200 if lo == 0 else lo + 400
        name = f"{lo}-{hi - 1}" if lo < 2800 else "2800+"
        mask = (rating >= lo) & (rating < hi) if lo < 2800 else rating >= lo
        band = bands[name] = counts(mask)
        if released is not None and 10 * band["released_solved"] < 7 * band["total"]:
            weak |= mask
    if released is not None:
        result["below_70"] = counts(weak)
    return result
