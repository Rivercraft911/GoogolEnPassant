"""Oriented KQvK graph and exact mate guarantees for a frozen greedy policy."""
import argparse
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import chess
import chess.syzygy
import numpy as np

from benchmarks.data.queen_distance import board_at
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.conversion import _wdl
from benchmarks.evaluation.rev2_matches import digest, read, save

N = 64**3  # Raw square triple. N represents queen loss or no valid position.
INF = 100  # At 99 prior reversible plies the referee can claim before move 100.
PARENTS = {
    6221: ("75abdec19f1ec85dee66a0ef1893bf2e5aceead329e6069252e211874794506d",
           "7f5f89a2d60403d7492b8568caa6b209e2da05fca01924cca2a651617da3c0e3"),
    6222: ("541477b736689f30664f00b78012442c75f75b15c4561d270e71e06a4617bfc2",
           "8844b29f6b923340c97bf2460cbf3a2906372e3c54ede18e3ff46ca127be9594"),
}
OLD = {
    "data": "059b6599df149ce43c91ef70fea8b07d7b8bc51c2f90450255eabde7dfba1fd6",
    "distance/data": "05845dd180a9667d49ade7094f87ca2e85e43de9b0b27392f50441d9635a5504",
}
SEED = 640701


def guard(work):
    if any((work / f).exists() for f in ("v63/control/STOP", "v64/STOP", "v64/queen/STOP")):
        raise SystemExit("STOP requested")


def cpu():
    import mlx.core as mx
    mx.set_default_device(mx.cpu)


def parent(work, seed):
    path = work / f"v63/book-confirm/models/book-candidate-{seed}/model.safetensors"
    weights, meta = PARENTS[seed]
    check(path.with_suffix(".json"), meta)
    return check(path, weights)


def solve(graph, action=None, stop=lambda: None):
    """Least fixed point from mate. A missing defender move differs from a queen capture.

    action[i] is the child chosen by the frozen attacker, or use every move
    optimally if action is None. Array slot -1 is reserved for an infinite rank.
    """
    attack, defend, mate = (graph[k] for k in ("attack", "defend", "mate"))
    n = len(mate)
    if action is not None:
        if action.shape != (n,) or not (attack == action[:, None]).any(1).all():
            raise ValueError("Frozen action is missing from the graph")
        if ((action == n-1) & (attack[:, 0] != n-1)).any():
            raise ValueError("Frozen action points at padding")
    a = np.full(n, INF, np.int16)
    d = np.where(mate, 0, INF).astype(np.int16)
    live = defend[:, 0] >= 0
    for _ in range(INF // 2):
        stop()
        child = d[attack].min(1) if action is None else d[action]
        a = np.minimum(child + 1, INF)
        # Padded defenses have rank zero and disappear in the max. A legal
        # capture leads to the last slot, which remains unsolved forever.
        worst = np.where(defend < 0, 0, a[defend]).max(1)
        new = np.where(live, np.minimum(worst+1, INF), d)
        if np.array_equal(new, d):
            break
        d = new
    if not (a[-1] == d[-1] == INF and np.array_equal(d, new)):
        raise ValueError("Invalid solution")
    return a, d


def build(work):
    """Legal edges in the same order as python-chess with the attacker as White."""
    attack = np.full((N+1, 36), N, np.int32)
    defend = np.full((N+1, 8), -1, np.int32)
    mate = np.zeros(N+1, bool)
    for raw in range(N):
        if raw % 1024 == 0:
            guard(work)
        board = board_at(raw, False)
        if board is None:
            continue
        k, q, b = raw // 4096, raw // 64 % 64, raw % 64
        legal = list(board.legal_moves)
        check_ = board.is_check()
        mate[raw] = not legal and check_
        for j, mv in enumerate(legal):
            defend[raw, j] = N if mv.to_square == q else raw + mv.to_square - b
        if check_:
            continue  # A defender already in check cannot have just moved.
        board.turn = chess.WHITE
        for j, mv in enumerate(board.legal_moves):
            scale = 4096 if mv.from_square == k else 64
            attack[raw, j] = raw + scale * (mv.to_square - mv.from_square)
    graph = dict(attack=attack, defend=defend, mate=mate)
    a, d = solve(graph, stop=lambda: guard(work))
    base = work / "v63/finish/distance/data"
    ref = read(check(base / "manifest.json", OLD["distance/data"]))
    with np.load(check(base / "table.npz", ref["files"]["table.npz"])) as old:
        groups = old["index"].ravel()
        ranks = old["distance"]
        for side, result in enumerate((d, a)):
            expected = ranks[2*groups+side]
            if not np.array_equal(np.where(expected < 0, INF, expected), result[:N]):
                raise ValueError("Disagrees with the Syzygy-checked distance table")
    # Every legal attacker state can play a nonterminal, nonzeroing move,
    # and every winning defender state has only such moves. A prospective
    # claim at clock 99 thus prevents any nonterminal win at the boundary.
    if not np.array_equal((defend[attack, 0] >= 0).any(1), attack[:, 0] != N):
        raise ValueError("Prospective fifty-move boundary needs special handling")
    return dict(**graph, optimal_a=a, optimal_d=d, groups=groups)


def move_ids(raw, children):
    """Return mover-oriented from/to indices, with zero for padded entries."""
    start = np.where((raw // 4096) != children // 4096, raw // 4096, raw // 64 % 64)
    end = np.where((raw // 4096) != children // 4096, children // 4096, children // 64 % 64)
    return np.where(children == N, 0, 64*start + end)


def excluded(work):
    from benchmarks.data.finish_positions import family, key, protection
    deny = protection(work)
    for directory, sha in OLD.items():
        base = work / "v63/finish" / directory
        meta = read(check(base / "manifest.json", sha))
        for name in ("train", "starts", "choices"):
            stamp = meta.get("files", {}).get(name+".json", meta.get(name))
            if stamp:
                for r in read(check(base / (name+".json"), stamp)):
                    deny.add(key(chess.Board(r["fen"])))
    previous = len(deny)
    first, second = (read(parent(work, s).with_suffix(".json")) for s in PARENTS)
    if first["shards"] != second["shards"] or sum(s["rows"] for s in first["shards"]) != 10_000_000:
        raise ValueError("Inconsistent 10M inputs")
    for shard in first["shards"]:
        guard(work)
        with np.load(check(work / "v61/data" / shard["file"], shard["sha256"])) as f:
            x = f["x"]
            if len(x) != shard["rows"]:
                raise ValueError("Unexpected training shard")
            small = x[np.count_nonzero(x, axis=1) <= 4]
            for p in np.unique(small, axis=0):
                deny.add(family(p))
    return deny, dict(prior_families=previous, with_pretraining=len(deny))


def pawn_roots(rng, tb, deny, stop):
    from benchmarks.data.finish_positions import draw_board, key
    counts = {(False, 2): 512, (False, 0): 128, (True, 2): 256, (True, 0): 128}
    rows = []
    for attempt in range(1_000_000):
        if attempt % 256 == 0:
            stop()
        extra = rng.choice(sorted({e for e, _ in counts}))
        board = draw_board(rng, before=True, extra=extra)
        if not board.is_valid() or board.is_game_over() or board.legal_moves.count() < 2:
            continue
        group = extra, _wdl(board, tb)
        if group not in counts or key(board) in deny:
            continue
        deny.add(key(board))
        rows.append(dict(fen=board.fen(), bishop=extra, wdl=group[1]))
        counts[group] -= 1
        if counts[group] == 0:
            del counts[group]
        if not counts:
            return rows
    raise RuntimeError(f"Insufficient fresh pawn starts {counts}")


def prepare(work):
    cpu()
    from benchmarks.data.finish_positions import key
    guard(work)
    out = work / "v64/queen/data"
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    graph = build(work)
    groups = graph["groups"]
    entries = np.flatnonzero(graph["optimal_a"] < INF)
    print("Oriented graph checked", len(entries), "attacker states", flush=True)
    deny, sizes = excluded(work)
    roots, allowed = {}, []
    for i in entries:
        roots.setdefault(int(groups[i]), int(i))
    for family, raw in roots.items():
        if family % 512 == 0:
            guard(work)
        if key(board_at(raw, True)) not in deny:
            allowed.append(family)
    rng = np.random.default_rng(SEED)
    sample = rng.choice(allowed, 2048, replace=False)
    # Uniformly select within each family without assuming every orbit is size eight.
    selected = set(sample)
    cases = {int(f): [] for f in sample}
    for i in entries:
        if groups[i] in selected:
            cases[int(groups[i])].append(int(i))
    queens = [dict(raw=int(rng.choice(cases[g])), black=bool(rng.integers(2))) for g in cases]
    pool = sorted(set(allowed) - selected)
    with chess.syzygy.open_tablebase(str(work / "v46/tables")) as tb:
        pawns = pawn_roots(random.Random(SEED), tb, deny, lambda: guard(work))
    guard(work)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        np.savez(stage / "graph.npz", **graph, pool=np.asarray(pool, np.int32))
        save(stage / "queens.json", queens)
        save(stage / "pawns.json", pawns)
        files = {p.name: digest(p) for p in sorted(stage.iterdir())}
        info = dict(**sizes, training_families=len(pool), heldout_queen=len(queens),
                    heldout_pawn=len(pawns), legal_attacks=len(entries),
                    legal_replies=int((graph["defend"] >= 0).sum()), mates=int(graph["mate"].sum()),
                    attacking_families=len(roots), seed=SEED, generator=digest(Path(__file__)),
                    python_chess=chess.__version__, files=files)
        save(stage / "manifest.json", info)
        stage.rename(out)
    print(info, flush=True)


def load_data(work):
    root = work / "v64/queen/data"
    spec = read(root / "manifest.json")
    with np.load(check(root / "graph.npz", spec["files"]["graph.npz"])) as f:
        return {k: f[k] for k in f.files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    prepare(parser.parse_args().work)
