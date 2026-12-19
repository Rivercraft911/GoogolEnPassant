"""Measure the targets seen by the optimizer. Rebuild a random sample with chess rules and CPU inference."""

import argparse
from collections import Counter
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.rev2_scale_cache import TRAIN_DEV, verify_file
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, save
from gep.board import encode_fen, predict

SEED, SAMPLES = 7113, 256


def rebuild(pieces, aux):
    """The input is always oriented with the player to move on the white side."""
    board = chess.Board(None)
    castle, ep = map(int, aux)
    for sq, value in enumerate(pieces.tolist()):
        if value:
            board.set_piece_at(sq, chess.Piece((value-1) % 6 + 1, value <= 6))
    for i, square in enumerate([chess.H1, chess.A1, chess.H8, chess.A8]):
        if castle & (1 << i):
            board.castling_rights |= chess.BB_SQUARES[square]
    if ep:
        board.ep_square = chess.A6 + ep - 1
    x, c, e, flip = encode_fen(board.fen())
    if not board.is_valid() or flip or c != castle or e != ep or not np.array_equal(x, pieces):
        raise ValueError("Board does not round-trip")
    return board


def sample(policy, x, aux, moves, mask, teacher):
    """Recreate the legal set from scratch, scoring it in the order used by the match player."""
    boards = [rebuild(p, a) for p, a in zip(x, aux, strict=True)]
    logits, _ = predict(policy, boards)
    ids = moves[:, :, 0].astype(np.int32) * 64 + moves[:, :, 1]
    legal = np.isfinite(logits)
    if not (np.array_equal(legal.sum(1), mask.sum(1)) and
            np.take_along_axis(legal, ids, axis=1)[mask].all()):
        raise ValueError("Different legal move set")
    for i, board in enumerate(boards):
        if len(set(ids[i, mask[i]])) != board.legal_moves.count():
            raise ValueError("Duplicate move or unrepresented promotion")
    values = np.take_along_axis(logits, ids, axis=1).astype(np.float64)
    values[~mask] = -np.inf
    weights = np.exp(values-values.max(1, keepdims=True))
    probabilities = weights / weights.sum(1, keepdims=True)
    error = float(np.max(np.abs(teacher-probabilities)))
    if not 0 <= error <= 1e-5:
        raise ValueError(f"CPU probability check failed at {error}")
    return dict(positions=len(boards), legal=int(mask.sum()), max_error=error,
                flips=int((probabilities.argmax(1) != teacher.argmax(1)).sum()),
                castling=int((aux[:, 0] > 0).sum()), en_passant=int((aux[:, 1] > 0).sum()))


def counts(scores, teacher, target, late):
    """Compare leading moves in archive order. An unscored move has no known archive value."""
    a, b = teacher.argmax(1), target.argmax(1)
    which = np.arange(len(a))
    x, y = scores[which, a], scores[which, b]
    best = scores.max(1)
    changed = a != b
    tied = changed & (y == x)
    if np.any(changed & (y < x)) or np.any(tied & (target[which, a] != target[which, b])):
        raise ValueError("A changed choice must have a higher archive target")
    data = dict(changed=changed, tie_changed=tied, missing=x < 0, missing_changed=(y > x) & (x < 0),
                below=(x >= 0) & (x < best), below_changed=(y > x) & (x >= 0),
                teacher_best=x == best, blend_best=y == best,
                known_gap=(x >= 0) & (best-x > .10),
                known_gap_changed=(y > x) & (x >= 0) & (best-x > .10))
    return {key: Counter(rows=int(mask.sum()), **{k: int((v & mask).sum()) for k, v in data.items()})
            for key, mask in (("late", late), ("other", ~late))}


def examine(path, index, policy):
    from benchmarks.training.rev2 import load_inputs

    x, aux, moves, mask, target, value = (np.asarray(a) for a in load_inputs(path, BLOCK, .8))
    with np.load(path, allow_pickle=False) as arrays:
        scores, raw = arrays["score"], arrays["teacher"]
    if not np.array_equal(scores.max(1), value):
        raise ValueError("Value target changed")
    ids = np.random.default_rng([SEED, index]).choice(BLOCK, SAMPLES, replace=False)
    archive = np.exp((scores[ids].astype(np.float64)-value[ids, None])/.02)
    archive[scores[ids] < 0] = 0.
    expected = .8 * raw[ids] + .2 * archive / archive.sum(1, keepdims=True)
    np.testing.assert_allclose(target[ids], expected, rtol=0, atol=2e-6)
    test = sample(policy, x[ids], aux[ids], moves[ids], mask[ids], raw[ids])
    totals = counts(scores, raw, target, (x != 0).sum(1) <= 12)
    return test, totals


def run(work, n, sha, selection):
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    folder = work/"v63/scale-cache"
    source = read(check(folder/f"manifest{n}.json", sha))
    if (source["selection"] != selection or source["teacher"] != L1 or source["dev"] != TRAIN_DEV
            or len(source["shards"]) != n or len(set(x["sha256"] for x in source["shards"])) != n):
        raise ValueError("Different scale cache")
    model = l1_long(check(work/"v23/kilroy/weights.safetensors", L1))
    totals = {k: Counter() for k in ("all", "late", "other")}
    samples, batches = Counter(), {}
    max_error = 0.
    for i, row in enumerate(source["shards"]):
        if any((work/p/"STOP").exists() for p in ("v63/scale-cache", "v63/control", "v27/control")):
            raise InterruptedError("Label check stopped")
        if (row["index"] != i or row["rows"] != BLOCK or row["file"] != f"shard{i:03d}.npz"
                or row["teacher"] != L1 or row["request"] != source["request"]):
            raise ValueError("Unexpected input or order")
        path = folder/row["file"]
        verify_file(path, row)
        proof, groups = examine(path, i, model)
        max_error = max(max_error, proof.pop("max_error"))
        samples.update(proof)
        batch = batches.setdefault(str(i//20), Counter())
        for k, summary in groups.items():
            totals[k].update(summary)
            totals["all"].update(summary)
            batch.update(summary)
        print(i+1, "of", n, "blocks", max_error, "max error", samples["flips"], "changes", flush=True)
    if totals["all"]["rows"] != n*BLOCK or samples["positions"] != n*SAMPLES:
        raise ValueError("Incomplete coverage")
    return dict(manifest=sha, selection=selection, teacher=L1, seed=SEED, per_block=SAMPLES,
                code=digest(Path(__file__)), mlx=mx.__version__, chess=chess.__version__, numpy=np.__version__,
                totals=totals, batches=batches, sample=dict(samples, max_error=max_error),
                compressed_bytes=sum(r["bytes"] for r in source["shards"]),
                legal=sum(r["legal"] for r in source["shards"]),
                preparation_s=sum(r["preparation_s"] for r in source["shards"]),
                inference_s=sum(r["seconds"] for r in source["shards"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--blocks", type=int, required=True, choices=range(1, 361), metavar="N")
    p.add_argument("--manifest", required=True)
    p.add_argument("--selection", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = run(a.work, a.blocks, a.manifest, a.selection)
    save(a.out, result)
    print(a.out.name, digest(a.out))


if __name__ == "__main__":
    main()
