"""Harvest sampled Blunder actions from a verified archive of paired continuations.

Branch ID is 4 * root row + 2 * proposal + rival. Ply zero is the forced
proposal and is never a training row. Game IDs come from the source archive.
"""
import argparse
from array import array
import json
from pathlib import Path
import resource
import sys
import tempfile

import chess
import numpy as np

from benchmarks.data.game_split import _placement
from benchmarks.evaluation.rev2_matches import digest, read
from benchmarks.selfplay.rev2_pairs import CAP, HORIZONS, RIVALS, inputs
from gep.board import encode_fen, legal_moves


SEED = 6160


def shuffle(points, endgame):
    """Permute root-mover outcomes once per branch, including immediate endings."""
    rng = np.random.default_rng(SEED)
    result = np.empty_like(points)
    for rival in range(2):
        for phase in (False, True):
            mask = endgame == phase
            group = points[mask, :, rival]
            result[mask, :, rival] = rng.permutation(group.ravel()).reshape(group.shape)
    return result


def load(data):
    meta = read(data / "manifest.json")
    for name, key in (("pairs.npz", "pairs_sha256"), ("games.json", "games_sha256")):
        if digest(data / name) != meta[key]:
            raise ValueError(f"Archive changed: {name}")
    if (meta["rivals"] != list(RIVALS) or meta["horizons"] != [*HORIZONS, "terminal"]
            or not 1 <= meta["cap"] <= CAP):
        raise ValueError("Unexpected paired rollout design")
    with np.load(data / "pairs.npz", allow_pickle=False) as archive:
        pairs = dict(archive)
    games = read(data / "games.json")
    n = len(games)
    scores = pairs["scores"]
    if (not n or n != meta["rows"] or scores.shape != (n, 2, 2, 3)
            or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()
            or pairs["endgame"].shape != (n,) or pairs["endgame"].dtype != bool
            or pairs["indices"].shape != (n, 2) or len(set(pairs["game"])) != n
            or any(len(a) != n for a in pairs.values())):
        raise ValueError("Invalid paired sample")
    return meta, pairs, games


def push(board, uci):
    move = board.push_uci(uci)
    if not move or move.uci() != uci or move.promotion not in (None, chess.QUEEN):
        raise ValueError(f"Invalid release move {uci}")
    return board.outcome(claim_draw=True)


def replay_root(i, game, pairs):
    if (game["game"] != pairs["game"][i] or len(game["root"]) < 10
            or len(game["moves"]) != 2 or len(set(game["moves"])) != 2
            or len(game["branches"]) != 2 or any(len(a) != 2 for a in game["branches"])):
        raise ValueError("Invalid game or proposal count")
    board = chess.Board()
    for ply, uci in enumerate(game["root"], 1):
        if push(board, uci):
            raise ValueError("Game terminated before proposals")
        if ply in (4, 10):
            key = "prefix_x" if ply == 4 else "opening_x"
            np.testing.assert_array_equal(encode_fen(board.fen())[0], pairs[key][i])
    if (board.occupied.bit_count() <= 12) != pairs["endgame"][i]:
        raise ValueError("Incorrect material stratum")
    actual, (row,) = inputs([board])
    for key, value in actual.items():
        expected = pairs[key][i]
        if key in ("legal", "m"):
            if expected[len(row):].any():
                raise ValueError("Nonempty root padding")
            expected = expected[:len(row)]
        np.testing.assert_array_equal(value[0], expected)
    for a, slot in enumerate(pairs["indices"][i]):
        if not 0 <= slot < len(row) or row[slot][1].uci() != game["moves"][a]:
            raise ValueError("Incorrect proposal slot")
    return board


def harvest(meta, pairs, games, blocked, check):
    points = pairs["scores"][..., -1]
    control = shuffle(points, pairs["endgame"])
    n = sum((len(line["moves"]) - 1) // (2 if rival == "book" else 1)
            for g in games for proposal in g["branches"]
            for rival, line in zip(RIVALS, proposal, strict=True))
    if not n:
        raise ValueError("No sampled moves")
    rows = {k: np.empty(n, np.int32) for k in ("game", "branch", "ply", "played")}
    rows.update(x=np.empty((n, 64), np.uint8), aux=np.empty((n, 2), np.uint8),
                score=np.empty(n, np.float32), shuffled=np.empty(n, np.float32),
                next=np.full(n, -1, np.int32))
    counts = np.empty(n, np.uint16)
    keys = array("H")
    j = 0
    for i, game in enumerate(games):
        check()
        root = replay_root(i, game, pairs)
        for a, r in np.ndindex(2, 2):
            line = game["branches"][a][r]
            moves = line["moves"]
            if not 1 <= len(moves) <= meta["cap"] or moves[0] != game["moves"][a]:
                raise ValueError("Wrong forced move or branch length")
            board, end = root.copy(), None
            for ply, uci in enumerate(moves):
                if end:
                    raise ValueError("Move after termination")
                if ply and (RIVALS[r] == "blunder" or board.turn == root.turn):
                    x, castle, ep, flip = encode_fen(board.fen())
                    if _placement(x) in blocked:
                        raise ValueError(f"Excluded position at root {i}, branch {a}/{r}, ply {ply}")
                    support = legal_moves(board, flip)
                    played = chess.Move.from_uci(uci)
                    slot = [move for _, move in support].index(played)
                    keys.extend(k for k, _ in support)
                    counts[j] = len(support)
                    rows["x"][j], rows["aux"][j] = x, (castle, ep)
                    rows["game"][j], rows["branch"][j] = game["game"], 4*i + 2*a + r
                    rows["played"][j], rows["ply"][j] = slot, ply
                    for field, values in (("score", points), ("shuffled", control)):
                        p = values[i, a, r]
                        rows[field][j] = p if board.turn == root.turn else 1 - p
                    if ply + 2 < len(moves):
                        rows["next"][j] = j + (2 if RIVALS[r] == "blunder" else 1)
                    j += 1
                end = push(board, uci)
            if not end or (end.result(), end.termination.name) != (line["result"], line["reason"]):
                raise ValueError("Wrong or missing terminal record")
            point = .5 if end.winner is None else float(end.winner == root.turn)
            start = sum(len(moves) > h for h in HORIZONS)
            if not (pairs["scores"][i, a, r, start:] == point).all():
                raise ValueError("Incorrect terminal score")
    if j != n:
        raise ValueError("Incorrect sampled action count")
    return rows, counts, keys


def pad(rows, counts, keys, check):
    """Expand compact move IDs only after releasing the source histories."""
    width = int(counts.max())
    moves = np.zeros((len(counts), width, 2), dtype=np.uint8)
    legal = np.empty(moves.shape[:2], dtype=bool)
    flat = np.frombuffer(keys, dtype=np.uint16)
    start = 0
    for i in range(0, len(counts), 4096):
        check()
        block = slice(i, i + 4096)
        mask = np.arange(width) < counts[block, None]
        legal[block] = mask
        stop = start + int(mask.sum())
        moves[block][mask] = np.column_stack(divmod(flat[start:stop], 64))
        start = stop
    rows.update(m=moves, legal=legal)


def run(data, out, exclude=(), stop=()):
    def check():
        if any(path.exists() for path in stop):
            raise SystemExit("Stop requested")

    check()
    if out.exists():
        raise FileExistsError(out)
    sources = {str(p): digest(p) for p in exclude}
    blocked = set()
    for path in exclude:
        with np.load(path, allow_pickle=False) as archive:
            x = archive["x"]
            if (x.ndim != 2 or x.shape[1] != 64 or x.dtype.kind not in "ui"
                    or (x < 0).any() or (x > 12).any()):
                raise ValueError(f"Invalid placements in {path}")
            blocked.update(map(_placement, x))
    manifest = digest(data / "manifest.json")
    meta, pairs, games = load(data)
    rows, counts, keys = harvest(meta, pairs, games, blocked, check)
    del pairs, games, blocked
    pad(rows, counts, keys, check)
    del keys
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        path = Path(temp) / "steps.npz"
        np.savez(path, **rows)
        check()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = dict(rows=len(counts), width=int(counts.max()), single_move=int((counts == 1).sum()),
                      roots=meta["rows"], branches=4 * meta["rows"], rivals=RIVALS,
                      actor_sha256=meta["models"]["blunder"]["weights_sha256"],
                      temperature=meta["continuation_temperature"], sample_seed=meta["seed"], cap=meta["cap"],
                      seed=SEED, manifest_sha256=manifest, pairs_sha256=meta["pairs_sha256"],
                      games_sha256=meta["games_sha256"], exclude_sha256=sources,
                      script_sha256=digest(Path(__file__)), steps_sha256=digest(path),
                      peak_rss_bytes=peak if sys.platform == "darwin" else peak * 1024)
        out.mkdir()
        path.replace(out / path.name)
        (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("exclude", "stop"):
        parser.add_argument("--" + name, type=Path, action="append", default=[])
    print(json.dumps(run(**vars(parser.parse_args())), indent=2), flush=True)


if __name__ == "__main__":
    main()
