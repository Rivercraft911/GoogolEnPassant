"""Measure how well a two-move preference transfers to another frozen rival."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import chess
import numpy as np

from benchmarks.evaluation.rev2_matches import digest, read
from benchmarks.selfplay.rev2_pairs import inputs, rng, RIVALS, HORIZONS


def _push(board, uci):
    if board.outcome(claim_draw=True) or not board.push_uci(uci):
        raise ValueError("Invalid game or move after termination")


def verify(path):
    """Replay forced lines and check terminal points from the original mover's seat."""
    meta = read(path / "manifest.json")
    for file, key in (("pairs.npz", "pairs_sha256"), ("games.json", "games_sha256")):
        if digest(path / file) != meta[key]:
            raise ValueError(f"Archive changed: {file}")
    if meta["rivals"] != list(RIVALS) or meta["horizons"] != [*HORIZONS, "terminal"]:
        raise ValueError("Unexpected rival or horizon order")
    games = read(path / "games.json")
    with np.load(path / "pairs.npz") as z:
        data = dict(z)
    n = len(games)
    scores = data["scores"]
    if (n != meta["rows"] or scores.shape != (n, 2, 2, 3) or len(set(data["game"])) != n
            or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()):
        raise ValueError("Invalid paired sample")
    roots, favorite = [], []
    for i, g in enumerate(games):
        if g["game"] != data["game"][i] or len(g["root"]) < 10 or len(set(g["moves"])) != 2:
            raise ValueError("Misaligned decision or repeated proposal")
        board = chess.Board()
        for uci in g["root"]:
            _push(board, uci)
        if (board.occupied.bit_count() <= 12) != data["endgame"][i]:
            raise ValueError("Wrong material stratum")
        roots.append(board)
        # Undo the generator's independent random ordering of the two proposals.
        order = np.array([0, 1])
        rng(meta["seed"], g["game"], 2).shuffle(order)
        favorite.append(int(order[0]))
        for a, r in np.ndindex(2, 2):
            line = g["branches"][a][r]
            b = board.copy()
            if line["moves"][0] != g["moves"][a] or len(line["moves"]) > meta["cap"]:
                raise ValueError("Wrong first move or length")
            for uci in line["moves"]:
                _push(b, uci)
            end = b.outcome(claim_draw=True)
            if not end or (end.result(), end.termination.name) != (line["result"], line["reason"]):
                raise ValueError("Bad terminal record")
            points = .5 if end.winner is None else float(end.winner == board.turn)
            start = sum(len(line["moves"]) > h for h in HORIZONS)
            if not (scores[i, a, r, start:] == points).all():
                raise ValueError("Wrong mover perspective or terminal value")
    actual, support = inputs(roots)
    for key in actual:
        np.testing.assert_array_equal(actual[key], data[key])
    for g, row, pair in zip(games, support, data["indices"], strict=True):
        if any(not 0 <= k < len(row) for k in pair) or [row[k][1].uci() for k in pair] != g["moves"]:
            raise ValueError("Misaligned proposal slot")
    return data, np.array(favorite), meta


def bootstrap(values, late, *, samples=20000, seed=610242):
    """Draw roots within material groups. Keep opponents and forced moves paired."""
    values = np.asarray(values, dtype=np.float64)
    late = np.asarray(late, dtype=bool)
    sums = np.zeros((samples, values.shape[1]))
    if len(late) != len(values) or not late.any() or late.all():
        raise ValueError("Missing material group")
    generator = np.random.default_rng(seed)
    for mask in (late, ~late):
        group = values[mask]
        for i in range(0, samples, 128):
            chunk = sums[i:i + 128]
            idx = generator.integers(len(group), size=(len(chunk), len(group)))
            chunk += group[idx].sum(axis=1)
    return np.quantile(sums / len(values), [.025, .975], axis=0).T


def contrast(scores, favorite, late):
    """Choose against each rival and grade on the other's terminal points."""
    gap = scores[:, 1] - scores[:, 0]
    pick = .5 + .5 * np.sign(gap)
    truth = gap[:, ::-1, -1, None]
    above_base = ((pick - favorite[:, None, None]) * truth).mean(axis=1)
    above_coin = ((pick - .5) * truth).mean(axis=1)
    values = np.column_stack([above_base, above_coin, above_base[:, 1:] - above_base[:, :1]])
    intervals = bootstrap(values, late)
    names = ["reply", "eight", "terminal"]
    keys = [f"{name}_vs_{ref}" for ref in ("blunder", "coin") for name in names]
    keys.extend(["eight_vs_reply", "terminal_vs_reply"])
    return {k: dict(points=float(v.mean()), ci95=ci.tolist(),
                    late=float(v[late].mean()), other=float(v[~late].mean()))
            for k, v, ci in zip(keys, values.T, intervals, strict=True)}


def repeated_contrast(scores, favorite, late):
    """Estimate the benefit of more labels per move using all subsets of four draws.

    Dimensions are decision, draw, proposal, rival, horizon. The grading target
    always uses all four completed games for the *other* rival.
    """
    scores = np.asarray(scores, dtype=np.float64)
    favorite = np.asarray(favorite)
    late = np.asarray(late)
    n = len(scores)
    if (scores.shape != (n, 4, 2, 2, 3) or favorite.shape != (n,) or late.shape != (n,)
            or late.dtype != bool or not np.isin(favorite, [0, 1]).all()
            or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()):
        raise ValueError("Expected four draws for each decision, move and rival")
    gap = scores[:, :, 1] - scores[:, :, 0]
    truth = gap[:, :, ::-1, -1].mean(axis=1)
    changes = {}
    for k in (1, 2, 4):
        choices = [.5 + .5 * np.sign(gap[:, subset].mean(axis=1))
                   for subset in combinations(range(4), k)]
        pick = np.mean(choices, axis=0)
        value = ((pick - favorite[:, None, None]) * truth[:, :, None]).mean(axis=1)
        for i, name in enumerate(("reply", "eight", "terminal")):
            changes[f"{name}_{k}_vs_blunder"] = value[:, i]
    for name in ("reply", "eight", "terminal"):
        changes[f"{name}_4_vs_1"] = changes[f"{name}_4_vs_blunder"] - changes[f"{name}_1_vs_blunder"]
    changes["terminal_4_vs_reply_4"] = changes["terminal_4_vs_blunder"] - changes["reply_4_vs_blunder"]
    ci = bootstrap(np.column_stack(list(changes.values())), late)
    return {key: dict(points=float(v.mean()), ci95=interval.tolist(),
                      late=float(v[late].mean()), other=float(v[~late].mean()))
            for (key, v), interval in zip(changes.items(), ci, strict=True)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data, favorite, meta = verify(args.data)
    row = dict(pairs_sha256=meta["pairs_sha256"], rows=len(favorite),
               endgame=int(data["endgame"].sum()), games=len(favorite) * 4,
               draws=20000, seed=610242, contrasts=contrast(data["scores"], favorite, data["endgame"]))
    with args.out.open("x") as stream:
        json.dump(row, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(row["contrasts"], indent=2))


if __name__ == "__main__":
    main()
