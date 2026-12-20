"""CPU-only setup, pinned players and fresh Book opening prefixes for the RL screen."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import chess
import numpy as np

from benchmarks.data.game_split import _placement
from benchmarks.evaluation.rev2_matches import book, digest, read, save
from benchmarks.selfplay.rev2_pairs import inputs, placement, sample

WORK = Path(__file__).resolve().parents[3] / "work"
PARENT = "book-candidate-6221"
RIVALS = (PARENT, "blunder-candidate-6211")
OTHER = "book-candidate-6222"
MODELS = {
    PARENT: "75abdec19f1ec85dee66a0ef1893bf2e5aceead329e6069252e211874794506d",
    RIVALS[1]: "9bf04fac3f361017cd9522fd5f17b4e36b20863c88a4f2f477c923adea9f3ca7",
    OTHER: "541477b736689f30664f00b78012442c75f75b15c4561d270e71e06a4617bfc2",
}
DEV = {
    "v61/openings/dev.json": "481b0e7c2e97c57c1c4b498583ea340b82567f8bce7d5638503a9fd299166539",
    "v63/openings/screen.json": "b2ef64ad28677092159d67fbdbe24a27c8b00d7de321d8750916cb09ae2eacc3",
    "v63/openings/final.json": "420c558643e19b8dabdbe13265b0d8da574d618102ec49939d7f00659e85c0f0",
}
BATCH = 12
SEED = 640710
TEMP = .65
CAP = 320
DENY = "26dc2f889ef01cd46dac614988a4984b714d4320f9322b9eb2d3bb975209bbd7"


def output(work):
    return work / "v64/rl"


def guard(work):
    for name in ("v63/control/STOP", "v64/STOP", "v64/rl/STOP"):
        if (work / name).exists():
            raise SystemExit(f"Stop requested via {name}")


def cpu(work):
    guard(work)
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(384 * 2**20)


def pinned(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed input {path}")
    return path


def weight(work, name):
    return pinned(work / "v61/runs/confirm" / name / "model.safetensors", MODELS[name])


def load(work, name):
    cpu(work)
    from benchmarks.training.rev2 import load_model
    return load_model(weight(work, name))


def infer(net, data):
    import mlx.core as mx
    if mx.default_device() != mx.cpu:
        raise RuntimeError("RL requires CPU")
    z, v, _ = net(*(mx.array(data[k]) for k in ("x", "aux", "m", "legal")))
    scores = np.asarray(z, np.float32)
    values = np.asarray(mx.sigmoid(v))
    if not np.isfinite(scores[data["legal"]]).all() or not np.isfinite(values).all():
        raise ValueError("Nonfinite output")
    return np.where(data["legal"], scores, -np.inf).astype(np.float64), values


def key(board):
    return sha256(placement(board)).hexdigest()


def row_key(x):
    return sha256(_placement(x)).hexdigest()


def checkpoints(line):
    board = chess.Board()
    hashes = {}
    for ply, move in enumerate(line, 1):
        if not board.push_uci(move):
            raise ValueError("Invalid prefix move")
        if ply in (4, 10, len(line)):
            hashes[ply] = key(board)
    if 4 not in hashes or board.outcome(claim_draw=True):
        raise ValueError("Need four or more live plies")
    return hashes


def dev_lines(work):
    return [line for path, sha in DEV.items() for line in book(pinned(work / path, sha))]


def exclusions(work):
    """Only read development openings and opaque hashes supplied by the grader."""
    blocked = {k for line in dev_lines(work) for k in checkpoints(line).values()}
    hashes = pinned(work / "v64/holdout/families.json", DENY)
    extra = read(hashes)
    if (not isinstance(extra, list) or not all(isinstance(s, str) and len(s) == 64
                                                and bytes.fromhex(s).hex() == s for s in extra)):
        raise ValueError("Expected SHA-256 hex exclusions")
    blocked.update(extra)
    return blocked


def stamp(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def prefixes(net, blocked, count, seed, check):
    """Sample fixed streams before finding out how a game goes."""
    accepted, starts, families, reasons = [], set(), Counter(), Counter()
    rng = np.random.default_rng(seed)
    while len(accepted) < count:
        if sum(reasons.values()) > 100 * count:
            raise ValueError("Too few eligible prefixes")
        boards = [chess.Board() for _ in range(BATCH)]
        draws = rng.random((10, BATCH))
        live, ids = boards, list(range(BATCH))
        for ply in range(10):
            check()
            if not live:
                break
            data, rows = inputs(live)
            z, _ = infer(net, data)
            picks = sample(z, draws[ply, ids], 1.25)
            keep = []
            for i, board, row, pick in zip(ids, live, rows, picks, strict=True):
                board.push(row[pick][1])
                if board.outcome(claim_draw=True):
                    reasons["terminal"] += 1
                elif ply == 3 and (key(board) in blocked or families[key(board)] >= 8):
                    reasons["family"] += 1
                else:
                    keep.append(i)
            ids, live = keep, [boards[i] for i in keep]
        for board in live:
            line = [m.uci() for m in board.move_stack]
            family, start = checkpoints(line).values()
            if families[family] >= 8 or start in starts or start in blocked:
                reasons["duplicate_or_blocked"] += 1
                continue
            families[family] += 1
            starts.add(start)
            accepted.append(line)
            if len(accepted) == count:
                break
    return accepted, dict(reasons)


def opening_file(work):
    return output(work) / "openings/lines.json"


def get_prefixes(work):
    path = opening_file(work)
    info = read(path.with_name("manifest.json"))
    lines = read(pinned(path, info["lines_sha256"]))
    if info["blocked"] != stamp(sorted(exclusions(work))) or info["seed"] != SEED:
        raise ValueError("Different opening exclusions or seed")
    return lines


def prepare(work):
    cpu(work)
    path = opening_file(work)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.with_name("manifest.json").exists():
        get_prefixes(work)
        return
    start = monotonic()
    blocked = exclusions(work)
    lines, rejected = prefixes(load(work, PARENT), blocked, 32 + 2048, SEED, lambda: guard(work))
    families = Counter(checkpoints(line)[4] for line in lines)
    save(path, lines)
    save(path.with_name("families.json"), sorted(families))
    meta = dict(lines_sha256=digest(path), families_sha256=digest(path.with_name("families.json")),
                seed=SEED, player=MODELS[PARENT], starts=len(lines), families=len(families),
                family_max=max(families.values()), blocked=stamp(sorted(blocked)),
                blocked_count=len(blocked), rejected=rejected, seconds=monotonic()-start)
    save(path.with_name("manifest.json"), meta)
    print(meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    prepare(parser.parse_args().work)
