"""Replay paired self-play and validate the recorded first student decisions.

    python -m benchmarks.selfplay.verify_paired_selfplay GAMES --out report.json

This checks records against one another, including declared ends, move ranks
and stored feature agreement. It does not regenerate model predictions.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import chess.pgn
import numpy as np

from gep.board import legal_moves
from .verify_half_arena import Reader, replay, require

RIVALS = ("echo-workspace", "echo", "compact-reply")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_decision(data, j, moves, offset):
    board = chess.Board()
    for move in moves[:offset]:
        board.push(move)
    ids, options = zip(*legal_moves(board, not board.turn))
    n = len(ids)
    require(2 <= n <= 80 and n == data["legal_count"][j], "Wrong legal count")
    np.testing.assert_array_equal(ids, data["move_ids"][j, :n])
    scores = data["scores"][j, :n].astype(float)
    top = np.argsort(-scores, kind="stable")[:2]
    np.testing.assert_array_equal(top, data["indices"][j])
    action = top[int((data["round"][j] - 1) % 2)]
    require(data["action"][j] == action and moves[offset] == options[action], "Wrong fork")
    p = np.exp(scores - scores.max())
    np.testing.assert_allclose(p / p.sum(), data["probabilities"][j, :n], rtol=1e-7)
    for key in ("probabilities", "hidden", "move_ids", "scores"):
        require(not np.any(data[key][j, n:]), "Nonzero padding")


def verify_rival(folder, name, stats, book):
    pgn = folder / (name + ".pgn")
    archive = folder / (name + ".npz")
    require(digest(pgn) == stats["pgn"] and digest(archive) == stats["archive"],
            "Recording hash mismatch")
    with np.load(archive, allow_pickle=False) as data:
        rows = dict(data)
    n = 4 * len(book)
    shapes = dict(round=(), white=(), legal_count=(), action=(), indices=(2,),
                  probabilities=(80,), scores=(80,), move_ids=(80,), hidden=(80, 32))
    for key, shape in shapes.items():
        col = rows[key]
        require(col.shape == (n, *shape) and np.isfinite(col).all(), f"Invalid {key}")
    games = {}
    ends = Counter()
    with pgn.open(encoding="utf-8") as stream:
        for j in range(n):
            game = chess.pgn.read_game(stream, Visitor=Reader)
            require(game and not game.errors, "Invalid PGN")
            white = game.headers["White"] == "student"
            require(game.headers["Black" if white else "White"] == name, "Wrong rival")
            r = int(game.headers["Round"]) - 1
            require(0 <= r < n // 2 and (r, white) not in games, "Invalid round")
            require(rows["round"][j] == r + 1 and rows["white"][j] == white, "Misaligned row")
            _, _, reason, point = replay(game, book[r // 2]["uci"], 240, white, f"{name}-{j}")
            ends[reason] += 1
            moves = tuple(game.mainline_moves())
            offset = 8 + int(not white)
            require(len(moves) > offset, "No student decision")
            check_decision(rows, j, moves, offset)
            code = {None: "C", 0: "L", .5: "D", 1: "W"}[point]
            games[r, white] = (code, reason, moves[:offset], moves[offset], j)
        require(chess.pgn.read_game(stream) is None, "Unexpected trailing game")
    require(dict(ends) == stats["ends"], "End counts disagree")
    pairs = []
    for i in range(len(book)):
        for white in (False, True):
            a, b = games[2 * i, white], games[2 * i + 1, white]
            require(a[2] == b[2] and a[3] != b[3], "Unmatched fork")
            for key in ("scores", "indices", "probabilities", "hidden", "move_ids"):
                np.testing.assert_array_equal(rows[key][a[4]], rows[key][b[4]])
            pairs.append((a, b))
    return pairs


def outcomes(pairs):
    gap = Counter()
    points = []
    for first, second in pairs:
        if "C" in (first[0], second[0]):
            gap["capped"] += 1
            continue
        delta = "LDW".index(first[0]) - "LDW".index(second[0])
        gap["first" if delta > 0 else "second" if delta < 0 else "tie"] += 1
        points.append(delta / 2)
    return dict(pairs=len(pairs), first=dict(Counter(a[0] for a, _ in pairs)),
                second=dict(Counter(b[0] for _, b in pairs)),
                endings=dict(Counter(row[1] for pair in pairs for row in pair)),
                better=dict(gap), score_gap_pp=100 * sum(points) / len(points) if points else None)


def overlap(pairs):
    """A rival can change which move fares better on the same history."""
    groups = defaultdict(list)
    for a, b in pairs:
        if "C" not in (a[0], b[0]):
            groups[a[2], a[3], b[3]].append("LDW".index(a[0]) - "LDW".index(b[0]))
    return dict(roots=len(groups), multi_rival=sum(len(v) > 1 for v in groups.values()),
                informative_twice=sum(sum(z != 0 for z in v) >= 2 for v in groups.values()),
                both_signs=sum(min(v) < 0 < max(v) for v in groups.values()))


def verify(folder, seeds):
    require(len(set(seeds)) == 2 and min(seeds) >= 0, "Need two distinct nonnegative seeds")
    seen, families, results = set(), set(), {}
    weights = None
    combined = []
    for seed in seeds:
        root = folder / str(seed)
        stats = json.loads((root / "stats.json").read_text())
        require(seed == stats["seed"], "Seed mismatch")
        if weights is None:
            weights = stats["weights"]
        require(set(weights) == set(RIVALS) and stats["weights"] == weights, "Different players")
        path = root / "openings.json"
        if "openings_sha256" in stats:
            require(stats["openings_sha256"] == digest(path), "Wrong book")
        book = json.loads(path.read_text())
        require(2 <= len(book) <= 12, "Invalid number of starts")
        for row in book:
            pair = tuple(row["uci"][:2])
            require(len(row["uci"]) == 8 and pair not in seen and row["family"] not in families,
                    "Invalid or repeated opening")
            seen.add(pair)
            families.add(row["family"])
        split, rivals = [], {}
        for name in RIVALS:
            pairs = verify_rival(root, name, stats[name], book)
            for i in range(1, len(pairs), 2):
                if split:
                    require(all(x[2:4] == y[2:4] for x, y in zip(pairs[i], split[i])),
                            "Student White decisions differ across rivals")
            rivals[name] = outcomes(pairs)
            split.extend(pairs)
        results[str(seed)] = dict(aggregate=outcomes(split), rivals=rivals, overlap=overlap(split))
        combined.extend(split)
    results.update(all=outcomes(combined), overlap=overlap(combined))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--train-seed", type=int, default=12501)
    parser.add_argument("--test-seed", type=int, default=12502)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    result = verify(args.folder, (args.train_seed, args.test_seed))
    rendered = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as out:
            print(rendered, file=out)
    print(rendered)


if __name__ == "__main__":
    main()
