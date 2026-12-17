"""Test both-view hits on 2,048 castling-free development boards after benchmarks.training.prefix_trial.

Supply --dev dev.npz, --candidate and --control model-65536.safetensors, and
--out for a fresh report. The candidate's sibling result.json pins all inputs.
"""
import argparse
import json
from pathlib import Path

import chess
import mlx.core as mx
import numpy as np

from gep.board import encode_fen, legal_moves

N, SEED, SAMPLES = 2048, 13881, 20000


def check_board(board, x, aux, moves):
    pieces, castle, ep, flip = encode_fen(board.fen())
    if castle or not np.array_equal(x, pieces) or tuple(aux) != (0, ep):
        raise ValueError(f"Encoding or en passant mismatch on {board.fen()}")
    expected = {divmod(k, 64) for k, _ in legal_moves(board, flip)}
    if len(moves) != len(expected) or set(map(tuple, moves)) != expected:
        raise ValueError(f"Legal move mismatch on {board.fen()}")


def inputs(dev):
    with np.load(dev, allow_pickle=False) as src:
        idx = np.flatnonzero(src["aux"][:, 0] == 0)[:N]
        if len(idx) != N:
            raise ValueError("Too few positions without castling rights")
        x, aux, m, count, scores, fen = (src[k][idx] for k in ("x", "aux", "m", "count", "score", "fen"))
    legal = np.arange(m.shape[1])[None] < count[:, None]
    if not np.isfinite(scores).all() or (scores[~legal] != -1).any() or (scores.max(1) < 0).any():
        raise ValueError("Missing or inconsistent labels")
    # File reflection commutes with the mover's rank flip. Keep the original
    # candidate order, including when two logits tie or several moves score best.
    x2 = x[:, np.arange(64) ^ 7]
    aux2 = aux.copy()
    aux2[:, 1] = np.where(aux[:, 1], 9 - aux[:, 1], 0)
    m2 = np.where(legal[..., None], m ^ 7, 0)
    for i, raw in enumerate(fen):
        board = chess.Board(raw.decode("ascii"))
        check_board(board, x[i], aux[i], m[i, legal[i]])
        check_board(board.transform(chess.flip_horizontal), x2[i], aux2[i], m2[i, legal[i]])
    both = [mx.array(np.concatenate([a, b]), dtype=mx.int32) for a, b in ((x, x2), (aux, aux2), (m, m2))]
    return both + [mx.array(np.tile(legal, (2, 1)))], scores, int(np.count_nonzero(aux[:, 1]))


def measure(path, name, data, scores):
    from gep.evaluation.evaluate import predict
    from gep.play import load_player

    logits, = predict(load_player(path, arch=name), data, batch=128)
    z = np.asarray(logits)
    if not np.isfinite(z).all():
        raise ValueError("Non-finite scores")
    chosen = z.argmax(1)
    if not np.asarray(data[-1])[np.arange(2*N), chosen].all():
        raise ValueError("Selected padding")
    chosen = chosen.reshape(2, N)
    hits = scores[np.arange(N), chosen] == scores.max(1)
    both = hits.all(0)
    report = dict(original=int(hits[0].sum()), reflected=int(hits[1].sum()),
                  matching_choice=int((chosen[0] == chosen[1]).sum()),
                  both=int(both.sum()), both_fraction=float(both.mean()))
    return both.astype(np.int8), report


def paired(delta):
    # Resampling the three outcome counts is equivalent to resampling
    # original boards as units with both players and both views kept together.
    counts = np.bincount(delta + 1, minlength=3)
    simulations = np.random.default_rng(SEED).multinomial(len(delta), counts / len(delta), size=SAMPLES)
    interval = np.quantile(100 * (simulations[:, 2] - simulations[:, 0]) / len(delta), [.025, .975])
    diff = 100 * float(delta.mean())
    return dict(gained=int(counts[2]), lost=int(counts[0]), delta_pp=diff,
                bootstrap95_pp=interval.tolist(), failed=bool(diff < -1 and interval[1] < -1),
                rule="Flag a loss greater than 1 point if the upper 95% interval endpoint is below -1 point.",
                seed=SEED, draws=SAMPLES)


def main():
    mx.set_default_device(mx.cpu)
    from gep.training.core import digest

    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("dev", "candidate", "control", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    trial = json.loads(args.candidate.with_name("result.json").read_text())
    files = {"shared-read": args.candidate, "compact-reply": args.control}
    hashes = dict(boards=digest(args.dev), weights={k: digest(v) for k, v in files.items()})
    if hashes != trial["sha256"] or trial["seen"] != 65536 or trial["steps"] != 64:
        parser.error("Expected prefix-trial development boards and matched 64-step checkpoints")
    data, scores, ep = inputs(args.dev)
    hit, arms = {}, {}
    for name, path in files.items():
        hit[name], arms[name] = measure(path, name, data, scores)
    result = dict(n=N, ep=ep, selection="First 2048 development positions without castling rights",
                  seen=trial["seen"], training_seed=trial["seed"], steps=trial["steps"],
                  sha256=hashes, arms=arms, comparison=paired(hit["shared-read"] - hit["compact-reply"]),
                  limits="Copied labels under symmetry. One warmup seed. Related boards may narrow the interval.")
    text = json.dumps(result, allow_nan=False, indent=2)
    with args.out.open("x") as stream:
        print(text, file=stream)
    print(text)


if __name__ == "__main__":
    main()
