"""Freeze paired-match opening books before observing any game results."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.game_split import _placement, _SWAP_COLORS
from gep.board import encode_fen, legal_moves, predict


SIZES = dict(dev=128, blunder=256, book=256, transfer=256, reserve=512)
SEED = 610062
TEMPERATURE = 1.25
PINS = {
    "v27/data/screen.json": "b01250d32af773deac3685e3567bbfdd999d8e96c0ed99449abb8124005ade92",
    "v27/data/long.json": "e1831f2b5978a88bd7545001fb24b0c031bcb3af473eecdd89d63b46973136b6",
    "v44/sweep.json": "1d17a5834ea6b5cc84902664522588bfff88f15b263e45c8c7eb569ddf15a824",
}


def placement(board):
    return _placement(encode_fen(board.fen())[0])


def replay(line):
    board = chess.Board()
    if len(line) < 4:
        raise ValueError("Missing four-ply prefix")
    for i, move in enumerate(line, 1):
        if not board.push_uci(move) or board.outcome(claim_draw=True):
            raise ValueError("Null move or terminal opening")
        if i == 4:
            prefix = placement(board)
    return prefix, encode_fen(board.fen())[0]


def previous(work):
    paths = ["v14/arena/book.json", "v27/bench/book.json", "v60/play/openings.json"]
    old, league, reserved = [json.loads((work / p).read_text()) for p in paths]
    lines = [row["uci"] for row in old] + sum(league["starts"].values(), []) + reserved
    prefixes, roots = set(), set()
    for line in lines:
        prefix, x = replay(line)
        prefixes.add(prefix)
        roots.add(_placement(x))
    return prefixes, roots, paths


def advance(boards, steps, rng, model):
    for _ in range(steps):
        if model is None:
            for board in boards:
                moves = list(board.legal_moves)
                board.push(moves[rng.integers(len(moves))])
        else:
            logits, flips = predict(model, boards)
            for b, scores, flip in zip(boards, logits, flips, strict=True):
                choices = legal_moves(b, flip)
                scores = scores[[i for i, _ in choices]]
                index = (scores + TEMPERATURE * rng.gumbel(size=len(scores))).argmax()
                b.push(choices[index][1])
        boards = [b for b in boards if not b.outcome(claim_draw=True)]
        if not boards:
            break
    return boards


def candidates(rng, model, prefixes, roots, stats, count=1024):
    pool = {}
    while len(pool) < count:
        batch = [chess.Board() for _ in range(128)]
        stats["attempts"] += len(batch)
        unique = []
        for board in advance(batch, 4, rng, model):
            prefix = placement(board)
            if prefix not in prefixes:
                prefixes.add(prefix)
                unique.append(board)
        for board in advance(unique, 8 if model is not None else 4, rng, model):
            key = placement(board)
            if key not in roots:
                roots.add(key)
                pool[key] = [move.uci() for move in board.move_stack]
    stats["candidates"] = len(pool)
    return pool


def views(key):
    board = np.frombuffer(key, dtype=np.uint8).reshape(8, 8)
    for orientation in (board, _SWAP_COLORS[board[::-1]]):
        yield orientation.tobytes()
        yield orientation[:, ::-1].tobytes()


def training_hits(work, keys):
    """Scan a conservative superset of V27, checking raw placements against V44."""
    from gep.training.core import digest

    for path, expected in PINS.items():
        if digest(work / path) != expected:
            raise ValueError(f"Changed source manifest {path}")
    screen, long, sweep = [json.loads((work / p).read_text()) for p in PINS]
    sources = dict(long["sources"])
    for shard in screen["train"]:
        sources.update(shard["sources"])
    manifest = work / "v7/ready/200m/manifest.json"
    if digest(manifest) != sweep["manifest"] or len(sources) != 125:
        raise ValueError("Unexpected V27 or V44 corpus")
    archives = json.loads(manifest.read_text())["archives"]
    expected = {meta["sha256"]: sweep["parts"][meta["file"]] for meta in archives.values()
                if meta["file"] in sweep["parts"]}
    lookup = {view: key for key in keys for view in views(key)}
    blocked = set()
    for source in sources.values():
        with np.load(work / "v7/ready/180m" / source["file"]) as data:
            x = data["x"]
        if (x.shape != (500000, 64) or x.dtype != np.uint8 or
                hashlib.sha256(x).hexdigest() != expected[source["sha256"]]):
            raise ValueError(f"Changed placements in {source['file']}")
        for row in x:
            key = lookup.get(row.tobytes())
            if key is not None:
                blocked.add(key)
    return blocked


def partition(policy, uniform, blocked, rng, sizes=SIZES):
    """Shuffle after deduplication so early books do not get all common prefixes."""
    groups = []
    for pool in (policy, uniform):
        lines = [line for key, line in pool.items() if key not in blocked]
        if len(lines) < sum(sizes.values()) // 2:
            raise ValueError("Insufficient fresh openings")
        rng.shuffle(lines)
        groups.append(iter(lines))
    return {name: [next(groups[i % 2]) for i in range(size)] for name, size in sizes.items()}


def validate(books, prefixes, roots, sizes=SIZES):
    """Independently replay each history and check both levels of separation."""
    seen_prefix, seen_root = set(prefixes), set(roots)
    rows = []
    for name, size in sizes.items():
        if len(books[name]) != size:
            raise ValueError(f"Wrong number of openings in {name}")
        for i, line in enumerate(books[name]):
            if len(line) != (12 if i % 2 == 0 else 8):
                raise ValueError("Wrong opening mix")
            prefix, x = replay(line)
            root = _placement(x)
            if prefix in seen_prefix or root in seen_root:
                raise ValueError("Repeated opening family or final placement")
            seen_prefix.add(prefix)
            seen_root.add(root)
            rows.append(x)
    return np.stack(rows)


def build(work, parent, out):
    from benchmarks.evaluation.family_eval import load_checkpoint
    from gep.training.core import digest, save_json

    if out.exists():
        raise FileExistsError(out)
    model, info = load_checkpoint(parent, expected="echo")
    if info["weights_sha256"] != "e8350fd38ca6ab681b063b73d93a79d203831cb43d241a40d3c8849853476392":
        raise ValueError("Expected release Blunder")
    prefixes, roots, paths = previous(work)
    taken, used = prefixes.copy(), roots.copy()
    rng = np.random.default_rng(SEED)
    stats = {}
    pools = []
    for label, player in [("policy", model), ("uniform", None)]:
        stats[label] = Counter()
        pools.append(candidates(rng, player, taken, used, stats[label]))
        print(label, stats[label], flush=True)
    blocked = training_hits(work, used - roots)
    books = partition(*pools, blocked, rng)
    x = validate(books, prefixes, roots | blocked)
    out.mkdir(parents=True)
    splits = {}
    for name, book in books.items():
        path = out / f"{name}.json"
        save_json(path, book)
        splits[name] = dict(count=len(book), policy=len(book) // 2, uniform=len(book) // 2,
                            sha256=digest(path))
    np.savez(out / "protected.npz", x=x)
    report = dict(seed=SEED, parent=info, temperature=TEMPERATURE, device="cpu",
                  order="Alternating Blunder 12 plies and uniform 8 plies. Blunder first.",
                  splits=splits, protected_sha256=digest(out / "protected.npz"),
                  protected_rows=len(x), previous={p: digest(work / p) for p in paths},
                  previous_prefixes=len(prefixes), previous_roots=len(roots),
                  training_sources=PINS, training_source_rows=62500000,
                  training_rejections=len(blocked), sampling=stats)
    save_json(out / "manifest.json", report)


if __name__ == "__main__":
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "parent", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    with mx.stream(mx.cpu):
        build(**vars(parser.parse_args()))
