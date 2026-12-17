"""Play both highest-ranked first moves from the same positions on CPU.

Provide three frozen, matched checkpoints and a fresh output directory.
Repeat --exclude to reject histories in prior opening books (JSON lists of
objects containing a uci move list) or SHA256 family lists from earlier pilots.
Uniform random play can overlap pretraining. The games are training signals,
not an arena rating. Keep trajectories, logits and hidden features private.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import chess
import mlx.core as mx
import numpy as np

if __name__ == "__main__":
    mx.set_default_device(mx.cpu)

from gep.board import legal_moves, predict
from gep.models.echo_workspace import EchoWorkspace
from gep.models.backbone import count_params
from gep.play import load_player
from gep.training.core import digest, save_json
from .half_arena import write_pgn
from .outcome_pilot import openings, softmax
from benchmarks.data.peer_future_probe import family

RIVALS = ("echo-workspace", "echo", "compact-reply")
CAP, SAMPLE, WIDTH = 240, 20, 80


def blocked_families(paths):
    families = set()
    for path in paths:
        records = json.loads(path.read_text())
        if isinstance(records, dict):
            records = records["excluded_family_sha256"]
        for row in records:
            if isinstance(row, str):
                if len(row) != 64 or len(bytes.fromhex(row)) != 32:
                    raise ValueError("Expected a SHA256 family digest")
                families.add(row.lower())
            else:
                board = chess.Board()
                for move in row["uci"]:
                    board.push_uci(move)
                    if len(board.move_stack) >= 4:
                        families.add(family(board))
    return families


def plan(seeds, prior=(), n=8):
    """Exclude known starts and separate the two splits by prefix and family."""
    if len(set(seeds)) != 2 or min(seeds) < 0 or not 2 <= n <= 12:
        raise ValueError("Use two distinct nonnegative seeds and 2 to 12 starts")
    excluded = blocked_families(prior)
    prefixes = set()
    groups = {}
    for seed in seeds:
        starts = []
        for board in openings(90, seed):
            pair = tuple(board.move_stack[:2])
            four = chess.Board()
            for move in board.move_stack[:4]:
                four.push(move)
            if pair in prefixes or {family(board), family(four)} & excluded:
                continue
            moves = legal_moves(board, False)
            if len(moves) < 2:
                continue
            # Guarantee a two-move choice even if the student plays Black.
            for _, move in moves:
                child = board.copy()
                child.push(move)
                if (child.outcome(claim_draw=True) or len(legal_moves(child, True)) < 2
                        or family(child) in excluded):
                    break
            else:
                starts.append(board)
                prefixes.add(pair)
                excluded.update([family(board), family(four)])
                if len(starts) == n:
                    break
        if len(starts) != n:
            raise ValueError("Insufficient non-overlapping openings")
        groups[seed] = starts
    return groups


class Recorder:
    """Expose inputs to the frozen 32-weight final move correction."""
    def __init__(self, anchor):
        self.anchor = anchor

    def __getattr__(self, key):
        return getattr(self.anchor, key)

    def delta(self, x):
        self.hidden = np.asarray(x)
        return self.anchor.delta(x)

    def __call__(self, *args):
        return EchoWorkspace.__call__(self, *args)


def record(idx, white, ids, scores, hidden):
    n = len(ids)
    if not 2 <= n <= WIDTH:
        raise ValueError("Unexpected number of legal moves at fork")

    def pad(values):
        array = np.zeros((WIDTH,) + values.shape[1:], dtype=values.dtype)
        array[:n] = values
        return array

    indices = np.argsort(-scores, kind="stable")[:2]
    return dict(round=idx + 1, white=white, legal_count=n, action=int(indices[idx % 2]),
                indices=indices, probabilities=pad(softmax(scores)), scores=pad(scores),
                hidden=pad(hidden[:n]), move_ids=pad(np.array(ids)))


def random_stream(seed, opening, white, continuation_seed=None):
    """Keep the exact original fork and vary only decisions after it."""
    base = [seed + 40000, opening, int(white)]
    draws = np.random.default_rng(base).random(SAMPLE)
    if continuation_seed is not None:
        # As Black, the student's first decision follows the rival's ply zero.
        # Rank and rival stay out of the stream so branches use common draws.
        start = 2 - int(white)
        rng = np.random.default_rng([*base, 1, continuation_seed])
        draws[start:] = rng.random(SAMPLE - start)
    return draws


def play(seed, starts, student, peer, continuation_seed=None):
    reader = Recorder(student)
    live = {(2 * i + rank, white): board.copy() for i, board in enumerate(starts)
            for rank in range(2) for white in (False, True)}
    draws = {(i, white): random_stream(seed, i, white, continuation_seed)
             for i in range(len(starts)) for white in (False, True)}
    games, rows = {}, {}
    for ply in range(CAP):
        batches = {True: [], False: []}
        for key, board in live.items():
            batches[board.turn == key[1]].append(key)
        for ours, keys in batches.items():
            if not keys:
                continue
            fork = ours and ply < 2
            model = reader if fork else (student if ours else peer)
            boards = [live[key] for key in keys]
            logits, flips = predict(model, boards)
            if fork:
                np.testing.assert_array_equal(logits, predict(student, boards)[0])
            for j, (idx, white) in enumerate(keys):
                board = live[idx, white]
                ids, options = zip(*legal_moves(board, flips[j]))
                scores = logits[j, list(ids)]
                if fork:
                    row = record(idx, white, ids, scores, reader.hidden[j])
                    rows[idx, white] = row
                    choice = row["action"]
                elif ply < SAMPLE:
                    cdf = np.cumsum(softmax(scores))
                    u = draws[idx // 2, white][ply]
                    choice = min(len(ids) - 1, np.searchsorted(cdf, u, side="right"))
                else:
                    choice = int(scores.argmax())
                board.push(options[choice])
                end = board.outcome(claim_draw=True)
                if end or ply + 1 == CAP:
                    result = end.result() if end else "*"
                    reason = end.termination.name if end else "PLY_LIMIT"
                    games[idx, white] = live.pop((idx, white)), result, reason
        if not live:
            break
    if len(games) != len(rows) or len(games) != 4 * len(starts):
        raise ValueError("Incomplete matchup")
    for i in range(len(starts)):
        for white in (False, True):
            first, second = rows[2 * i, white], rows[2 * i + 1, white]
            if first["action"] == second["action"]:
                raise ValueError("Forks used the same move")
            for key in ("scores", "indices", "probabilities", "hidden", "move_ids"):
                np.testing.assert_array_equal(first[key], second[key])
    return games, {k: np.stack([rows[idx][k] for idx in sorted(rows)]) for k in rows[0, True]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*RIVALS, "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--train-seed", type=int, default=12501)
    parser.add_argument("--test-seed", type=int, default=12502)
    parser.add_argument("--pairs", type=int, default=8, help="Distinct opening histories per split")
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--continuation-seed", type=int,
                        help="Resample after the student chooses, preserving every fork")
    args = parser.parse_args(argv)
    if args.continuation_seed is not None and args.continuation_seed < 0:
        parser.error("--continuation-seed must be nonnegative")
    mx.set_default_device(mx.cpu)
    mx.disable_compile()
    paths = {k: getattr(args, k.replace("-", "_")) for k in RIVALS}
    hashes = {k: digest(v) for k, v in paths.items()}
    models = {k: load_player(v, arch=k) for k, v in paths.items()}
    if any(2 * count_params(p) >= 942057 for p in models.values()):
        raise ValueError("Player exceeds half-Pawn budget")
    groups = plan((args.train_seed, args.test_seed), args.exclude, args.pairs)
    args.out.mkdir(parents=True)
    for seed, starts in groups.items():
        out = args.out / str(seed)
        out.mkdir()
        book = [dict(uci=[m.uci() for m in b.move_stack], family=family(b)) for b in starts]
        save_json(out / "openings.json", book)
        stats = dict(weights=hashes, seed=seed, continuation_seed=args.continuation_seed,
                     openings_sha256=digest(out / "openings.json"),
                     exclusions=[digest(p) for p in args.exclude])
        for rival, peer in models.items():
            games, data = play(seed, starts, models[RIVALS[0]], peer, args.continuation_seed)
            pgn, archive = out / (rival + ".pgn"), out / (rival + ".npz")
            write_pgn(pgn, games, ("student", rival))
            np.savez(archive, **data)
            ends = Counter(v[2] for v in games.values())
            stats[rival] = dict(pgn=digest(pgn), archive=digest(archive), ends=dict(ends))
            print(seed, rival, dict(ends), flush=True)
        save_json(out / "stats.json", stats)
    if hashes != {k: digest(v) for k, v in paths.items()}:
        raise ValueError("Checkpoint changed during generation")


if __name__ == "__main__":
    main()
