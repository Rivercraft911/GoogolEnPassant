"""CPU data feasibility only. Reserve bucket zero for this pilot, never for fitting."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import chess
import mlx.core as mx
import numpy as np

from gep.board import encode_boards, encode_fen, legal_moves, predict


def family(board):
    pieces, castle, _, _ = encode_fen(board.fen())
    a = pieces.tobytes()
    if not castle:
        a = min(a, pieces.reshape(8, 8)[:, ::-1].tobytes())
    return hashlib.sha256(a + bytes([castle])).hexdigest()


def pilot_openings(rng, count=96):
    seen, boards = set(), []
    while len(boards) < count:
        b = chess.Board()
        for _ in range(4):
            options = list(b.legal_moves)
            b.push(options[int(rng.integers(len(options)))])
        key = family(b)
        if int(key, 16) % 16 == 0 and key not in seen and not b.outcome(claim_draw=True):
            seen.add(key)
            boards.append(b)
    return boards


def choices(player, boards, rng, n=1, greedy=False):
    scores, flips = predict(player, boards)
    for board, logits, flip in zip(boards, scores, flips, strict=True):
        legal = legal_moves(board, flip)
        if len(legal) < n:
            yield []
            continue
        v = np.array([logits[k] for k, _ in legal], dtype=np.float64)
        if greedy:
            ids = [v.argmax()]
        else:
            # Sample without replacement at temperature one.
            ids = np.argsort(-(v + rng.gumbel(size=len(v))))[:n]
        yield [legal[i][1] for i in ids]


def collect(student, peer, seed):
    rng = np.random.default_rng(seed)
    starts = pilot_openings(rng)
    roots = []
    for j in range(2):
        boards = starts[j::2]
        for ply in range(6 + j):
            actor = (student, peer)[(ply + j) % 2]
            live = []
            for b, (move,) in zip(boards, choices(actor, boards, rng), strict=True):
                b.push(move)
                if not b.outcome(claim_draw=True):
                    live.append(b)
            boards = live
        roots.extend(boards)
    branches, pairs = [], []
    for b, moves in zip(roots, choices(student, roots, rng, n=2), strict=True):
        if len(moves) < 2:
            continue
        pair = [b.copy(), b.copy()]
        for successor, move in zip(pair, moves, strict=True):
            successor.push(move)
        if any(s.outcome(claim_draw=True) for s in pair):
            continue
        branches.extend(pair)
        pairs.append((b, *pair))
    for b, (reply,) in zip(branches, choices(peer, branches, rng, greedy=True), strict=True):
        b.push(reply)
    groups, seen = {True: [], False: []}, set()
    for b, a, c in pairs:
        if any(s.outcome(claim_draw=True) for s in (a, c)) or len(groups[b.turn]) >= 32:
            continue
        if not a.turn == b.turn == c.turn:
            raise ValueError("Incorrect mover after two plies")
        keys = {family(s) for s in (b, a, c)}
        if len(keys) != 3 or keys & seen:
            continue
        groups[b.turn].append((b, a, c))
        seen |= keys
    if any(len(g) != 32 for g in groups.values()):
        raise ValueError("Insufficient distinct pairs. Increase pilot opening count.")
    return [b for rows in groups.values() for triple in rows for b in triple], sorted(seen)


def checked_features(peer, boards):
    x, aux, flips = encode_boards(boards)
    mirrors = [b.mirror() for b in boards]
    y, other, mirror_flips = encode_boards(mirrors)
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(aux, other)
    for b, f, m, mf in zip(boards, flips, mirrors, mirror_flips, strict=True):
        if f == mf or {k for k, _ in legal_moves(b, f)} != {k for k, _ in legal_moves(m, mf)}:
            raise ValueError("Color symmetry failure")
    z = peer.features(mx.array(x), mx.array(aux))
    features = np.asarray(z.mean(axis=1)).reshape(64, 3, 96)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite labels")
    return features


def match(p, t):
    correct = np.square(p - t).sum(axis=(1, 2))
    other = np.square(p - t[:, ::-1]).sum(axis=(1, 2))
    return float(np.mean((correct < other) + .5 * (correct == other)))


def main():
    mx.set_default_device(mx.cpu)
    from gep.play import load_player
    from gep.training.core import digest

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("student", "peer", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=716029)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output file")
    student = load_player(args.student, arch="compact-reply")
    peer = load_player(args.peer, arch="echo")
    start = perf_counter()
    boards, excluded = collect(student, peer, args.seed)
    z = checked_features(peer, boards)
    t = z[:, 1:].astype(np.float64)
    distances = np.linalg.norm(t[:, 0] - t[:, 1], axis=-1)
    cache = t.astype(np.float16).astype(np.float64)
    collapsed = np.repeat(t.mean(axis=1, keepdims=True), 2, axis=1)
    result = dict(seed=args.seed, device="cpu", roots=64, white=32, black=32,
                  symmetry_checks=len(boards), targets=128, channels=96,
                  minimum_l2=float(distances.min()), median_l2=float(np.median(distances)),
                  median_quantization_l2=float(np.median(np.linalg.norm(t - cache, axis=-1))),
                  fp16_roundtrip_match=match(cache, t), collapsed_match=match(collapsed, t),
                  seconds=round(perf_counter() - start, 3),
                  student_sha256=digest(args.student), peer_sha256=digest(args.peer))
    print(json.dumps(result, indent=2))
    result["excluded_family_sha256"] = excluded
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
