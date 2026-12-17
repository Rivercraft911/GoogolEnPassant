"""Small NumPy prefilter for encoded standard-chess boards."""
import numpy as np


def impossible_inventory(x, *, bishop_colors=True):
    """Return True for any board requiring more promotions than missing pawns.

    Inputs use the project's 1-6 and 7-12 piece codes. This is a necessary
    condition for reachability and should accompany other legality checks.
    """
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != 64:
        raise ValueError("Expected N boards of 64 squares")
    bad = np.zeros(len(x), dtype=bool)
    squares = np.arange(64)
    dark = (squares // 8 + squares % 8) % 2 == 0
    for shift in (0, 6):
        def count(piece):
            return (x == shift + piece).sum(axis=1, dtype=np.int16)

        need = count(1)
        need += np.maximum(count(2) - 2, 0)
        need += np.maximum(count(4) - 2, 0)
        need += np.maximum(count(5) - 1, 0)
        bishops = count(3)
        if bishop_colors:
            on_dark = ((x == shift + 3) & dark).sum(axis=1, dtype=np.int16)
            need += np.maximum(on_dark - 1, 0)
            need += np.maximum(bishops - on_dark - 1, 0)
        else:
            need += np.maximum(bishops - 2, 0)
        bad |= need > 8
    return bad
