"""Evaluate each oriented KQvK attack once, then solve the actual frozen policy."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import chess
import numpy as np

from benchmarks.data.queen_distance import board_at
from benchmarks.data.rev2_cache import check
from benchmarks.data.v64_queen import INF, N, PARENTS, cpu, guard, load_data, move_ids, parent, solve
from benchmarks.evaluation.rev2_matches import digest, read, save

BATCH = 8
CHUNK = 8192


def tensors(raw, children):
    """Exactly the material and from/to codes used by gep.board after color normalization."""
    pieces = np.zeros((len(raw), 64), np.int32)
    pieces[np.arange(len(raw))[:, None], np.column_stack((raw // 4096, raw // 64 % 64, raw % 64))] = [6, 5, 12]
    ids = move_ids(raw[:, None], children)
    return pieces, np.zeros((len(raw), 2), np.int32), np.stack(divmod(ids, 64), axis=-1), children != N


def choose(logits, children, ids):
    """Preserve python-chess's descending source and destination order on exact ties.

    After mirroring ranks for Black, that ordering need not match White's.
    """
    legal = children != N
    if not np.isfinite(logits[legal]).all() or not (logits[~legal] < -1e7).all():
        raise ValueError("Invalid masked policy")
    top = logits == logits.max(1, keepdims=True)
    ix = np.where(top, ids ^ (56*64+56), -1).argmax(1)
    row = np.arange(len(children))
    winners = np.stack((children[row, logits.argmax(1)], children[row, ix]))
    two = np.partition(logits, -2, axis=1)[:, -2:]
    return winners, two[:, 1] - two[:, 0]


def verify_policy(net, graph, raw, chosen, margins, stop):
    from benchmarks.selfplay.half_arena import choices
    # Re-encode using the ordinary deployment player, including narrow margins.
    indices = np.unique(np.r_[np.argsort(margins)[:64], np.flatnonzero(margins <= .0001),
                               np.random.default_rng(640704).choice(len(raw), 64, replace=False)])
    for j, black in enumerate((False, True)):
        for start in range(0, len(indices), BATCH):
            stop()
            points = raw[indices[start:start+BATCH]]
            boards = [board_at(i, True) for i in points]
            if black:
                boards = [b.mirror() for b in boards]
            for i, b, mv in zip(points, boards, choices(net, boards), strict=True):
                b.push(mv)
                board = b.mirror() if black else b
                child = 4096*board.king(chess.WHITE) + 64*chess.msb(board.queens) + board.king(chess.BLACK)
                if chosen[j, i] != child or child not in graph["attack"][i]:
                    raise RuntimeError(f"Deployment decision disagrees at {i}, Black={black}")
    return 2*len(indices)


def infer(net, graph, folder, stop):
    import mlx.core as mx
    raw = np.flatnonzero(graph["attack"][:, 0] != N).astype(np.int32)
    chosen = np.full((2, N+1), N, np.int32)
    margins = np.empty(len(raw), np.float32)
    start = monotonic()
    for part in range(0, len(raw), CHUNK):
        stop()
        points = raw[part:part+CHUNK]
        file = folder / f"part-{part}.npz"
        stamp = file.with_suffix(".json")
        if not stamp.exists():
            block = graph["attack"][points]
            pieces, aux, moves, legal = tensors(points, block)
            batches = []
            for first in range(0, len(points), BATCH):
                stop()
                args = [mx.array(x[first:first+BATCH]) for x in (pieces, aux, moves, legal)]
                batches.append(np.asarray(net(*args)[0]))
            output = np.concatenate(batches)
            local, gaps = choose(output, block, 64*moves[..., 0] + moves[..., 1])
            np.savez(file, decisions=local, margins=gaps)
            save(stamp, dict(digest=digest(file), count=len(points)))
            print(folder.name, part + len(points), "/", len(raw),
                  f"{monotonic() - start:.1f}s", flush=True)
        with np.load(check(file, read(stamp)["digest"])) as cache:
            chosen[:, points] = cache["decisions"]
            margins[part:part+len(points)] = cache["margins"]
    count = verify_policy(net, graph, raw, chosen, margins, stop)
    return chosen, dict(positions=len(raw), checked_decisions=count, ties=int((margins == 0).sum()),
                        different_by_color=int((chosen[0] != chosen[1]).sum()))


def solved(graph, chosen, stop):
    results = []
    for j, action in enumerate(chosen):
        if j == 1 and np.array_equal(action, chosen[0]):
            results.append(results[0])
            continue
        a, d = solve(graph, action, stop)
        if (a < graph["optimal_a"]).any() or (d < graph["optimal_d"]).any():
            raise RuntimeError("Frozen attacker cannot exceed the optimal policy")
        results.append((a, d))
    return dict(a=np.stack([x[0] for x in results]), d=np.stack([x[1] for x in results]), action=chosen)


def load_table(folder):
    report = read(folder / "solve.json")
    with np.load(check(folder / "ranks.npz", report["ranks"])) as archive:
        return {k: archive[k] for k in archive.files}


def evaluate(work, graph, path, name):
    cpu()
    import mlx.core as mx
    from benchmarks.evaluation.family_eval import load_checkpoint
    if mx.default_device() != mx.cpu:
        raise RuntimeError("CPU required")
    stop = lambda: guard(work)
    stop()
    root = work / "v64/queen"
    folder = root / "solves" / name
    folder.mkdir(parents=True, exist_ok=True)
    net, meta = load_checkpoint(path, expected="rev2")
    if (meta["params"], meta["size"], meta["variant"], meta["passes"]) != (982214, "book", "echo", 2):
        raise ValueError("Expected two-pass Rev 2 Book")
    spec = dict(player=meta, graph=read(root / "data/manifest.json")["files"]["graph.npz"],
                evaluator=digest(Path(__file__)), solver=digest(Path(__file__).parents[1] / "data/v64_queen.py"),
                batch=BATCH, mlx=mx.__version__, device="cpu", python_chess=chess.__version__)
    save(folder / "plan.json", spec)
    out = folder / "solve.json"
    if out.exists():
        if read(out)["plan"] != digest(folder / "plan.json"):
            raise ValueError("Different solve configuration")
        load_table(folder)
        return
    chosen, info = infer(net, graph, folder, stop)
    exact = solved(graph, chosen, stop)
    stats = dict(won_by_color=(exact["a"] < INF).sum(1).tolist(),
                 worst_certified=int(exact["a"][exact["a"] < INF].max(initial=0)))
    with TemporaryDirectory(dir=folder) as temp:
        temp = Path(temp) / "ranks.npz"
        np.savez(temp, **exact)
        temp.replace(folder / temp.name)
    save(out, dict(**info, **stats, ranks=digest(folder / "ranks.npz"), plan=digest(folder / "plan.json")))
    print(name, info, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=PARENTS, nargs="+", default=list(PARENTS))
    args = parser.parse_args()
    guard(args.work)
    graph = load_data(args.work)
    for seed in args.seed:
        evaluate(args.work, graph, parent(args.work, seed), f"{seed}-parent")
