"""Recover the V25 training-only reply pairs and ask L1-long for soft legal replies.

Cache only under WORK/v64/repr. No fitting, opening suites or new games.
"""

import argparse
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, save
from benchmarks.selfplay.rev2_pairs import inputs


QUERY = "2f06800ae9cf7fbe9040c55117a870a64ce3da912aa2639b013254bda8f56dff"
SCORES = "43b10def82a245f8f65cf0097758af7966e8fc998baf039d9ccb2228ce50cd3a"
ROWS, BATCH = 6144, 32


def guard(work):
    for rel in ("v63/control/STOP", "v64/STOP", "v64/repr/STOP"):
        if (work / rel).exists():
            raise InterruptedError(f"Stopped at {rel}")


def training_pairs(work):
    guard(work)
    with np.load(check(work / "v25/data_review/query.npz", QUERY)) as raw:
        data = dict(raw)
    with np.load(check(work / "v25/train_scores/verified.npz", SCORES)) as done:
        np.testing.assert_array_equal(data["index"], done["index"])
        # Four integer scores for each of AX, AY, BX, BY from the root player's side.
        points = done["wdl"].reshape(ROWS, 2, 2)
    if (len(set(data["index"])) != ROWS or np.any((points < 0) | (points > 2000))
            or np.bincount(data["group"]).tolist() != [2048] * 3):
        raise ValueError("Unexpected V25 rows, scores or strata")
    gap = points[:, :, 0] - points[:, :, 1]
    active = (gap[:, 0] * gap[:, 1] < 0) & (np.abs(gap).min(axis=1) > 50)
    if active.sum() != 2690:
        raise ValueError("Different active reply labels")
    return data, active


def child(row, key):
    board = chess.Board(row["fen"])
    if not board.push_uci(row[key]) or board.outcome(claim_draw=True):
        raise ValueError("Expected a live board after the proposed move")
    return board


def blocks(work, data):
    for lo in range(0, ROWS, BATCH):
        guard(work)
        items = [{k: str(data[k][i]) for k in ("fen", "a", "b", "x", "y")}
                 for i in range(lo, lo + BATCH)]
        yield lo, items, [child(r, k) for r in items for k in ("a", "b")]


def generate(work):
    guard(work)
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    policy = l1_long(check(work / "v23/kilroy/weights.safetensors", L1))
    data, _ = training_pairs(work)
    directory = work / "v64/repr"
    directory.mkdir(parents=True, exist_ok=True)
    meta = dict(query=QUERY, weights=L1, mlx=mx.__version__, chess=chess.__version__,
                device="cpu", batch=BATCH, pieces="side to move", replies="queen promotions")
    save(directory / "source.json", meta)
    hashes = {}
    for lo, _, boards in blocks(work, data):
        dest = directory / f"soft-{lo:04}.npz"
        if not dest.exists():
            batch, _ = inputs(boards)
            logits = np.asarray(policy(*(mx.array(batch[k]) for k in ("x", "aux", "m", "legal")))[0])
            if logits.shape != batch["legal"].shape or not np.isfinite(logits).all():
                raise ValueError("Invalid teacher logits")
            temp = dest.with_suffix(".tmp.npz")
            np.savez(temp, logits=logits, moves=batch["m"], legal=batch["legal"])
            temp.replace(dest)
        hashes[dest.name] = digest(dest)
        if lo % (BATCH * 16) == 0:
            print(lo + BATCH, "of", ROWS, flush=True)
    guard(work)
    save(directory / "soft.json", dict(**meta, hashes=hashes))


def cached(work, data):
    directory = work / "v64/repr"
    spec = read(directory / "soft.json")
    if (spec["weights"], spec["query"], spec["batch"], spec["chess"], spec["device"]) != (
            L1, QUERY, BATCH, chess.__version__, "cpu"):
        raise ValueError("Incompatible soft labels")
    for lo, items, boards in blocks(work, data):
        batch, rows = inputs(boards)
        path = directory / f"soft-{lo:04}.npz"
        with np.load(check(path, spec["hashes"][path.name])) as z:
            np.testing.assert_array_equal(z["legal"], batch["legal"])
            np.testing.assert_array_equal(z["moves"], batch["m"])
            logits = z["logits"].astype(float)
        for j, (board, legal) in enumerate(zip(boards, rows, strict=True)):
            x = logits[j, :len(legal)]
            p = np.exp(x - x.max())
            yield lo + j // 2, items[j // 2], board, [m for _, m in legal], p / p.sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    generate(parser.parse_args().work.resolve())
