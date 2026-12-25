"""Measure greedy exits on a single traversal, with no edits to Book's state."""
import argparse
from pathlib import Path
from time import monotonic

import mlx.core as mx
import numpy as np

from benchmarks.evaluation import v66
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.models.rev2 import _BoardReadout
from benchmarks.training.split_qkv import _block
from gep.models.backbone import sightlines
from gep.models.echo import EchoModel

DEPTHS = v66.DEPTHS
BATCH = 128


def traversal(net, x, aux, moves, legal, depths=DEPTHS, *, raw=False):
    """Read normalized copies only. Always feed the unnormalized state to the next pass."""
    if not depths or sorted(set(depths)) != list(depths) or depths[0] < 1:
        raise ValueError("Need distinct, increasing depths")
    state = net.piece(x) + net.square
    state = state + (net.castle(aux[:, 0]) + net.ep(aux[:, 1]))[:, None]
    state = state.astype(net.blocks[0].qkv.weight.dtype)
    masks = sightlines(x).astype(state.dtype)

    def bias(mix):
        return net._relative(net.templates(mix[..., :16])) + mix[..., 16:] @ masks

    reads, metrics = [], []
    prev = older = None
    for d in range(1, depths[-1] + 1):
        for block in net.blocks:
            state = _block(block, state, bias)
        view = _BoardReadout(net, state)
        norm = view.features(x, aux)
        if d in depths:
            z, value, _ = EchoModel.__call__(view, x, aux, moves, legal)
            reads.append((z, value))
            def delta(other):
                if other is None:
                    return mx.zeros_like(value)
                return mx.sqrt(mx.mean(mx.square(norm-other), axis=(1, 2)))
            metrics.append(mx.stack((delta(prev), delta(older),
                                     mx.sqrt(mx.mean(mx.square(state), axis=(1, 2)))), axis=-1))
        older, prev = prev, norm
    z, v = (mx.stack(list(a)) for a in zip(*reads))
    if raw:
        return z, v
    p = mx.softmax(z, axis=-1)
    return (mx.argmax(z, axis=-1), mx.max(p, axis=-1), mx.sigmoid(v),
            mx.stack(metrics), mx.all(mx.isfinite(z)) & mx.all(mx.where(legal, True, z < -1e7)))


def inputs(source, start, n):
    x, aux, moves, count = source
    s = slice(start, start+n)
    return (mx.array(x[s], mx.int32), mx.array(aux[s], mx.int32), mx.array(moves[s], mx.int32),
            mx.array(np.arange(moves.shape[1]) < count[s, None]))


def time_and_verify(net, sample, stop, depths=DEPTHS):
    """Check every requested exit on the same boards, time independent single-board calls."""
    z, v = traversal(net, *sample, depths=depths, raw=True)
    mx.eval(z, v)
    baseline, rows = net.passes, {}
    one = [x[:1] for x in sample]
    try:
        for i, d in enumerate(depths):
            stop()
            net.passes = d
            a, b, _ = net(*sample)
            np.testing.assert_allclose(np.asarray(z[i]), np.asarray(a), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(np.asarray(v[i]), np.asarray(b), atol=1e-5, rtol=1e-5)
            np.testing.assert_array_equal(np.asarray(z[i]).argmax(1), np.asarray(a).argmax(1))
            elapsed = []
            for step in range(6):
                before = monotonic()
                mx.eval(net(*one)[0])
                if step:
                    elapsed.append(monotonic()-before)
            rows[str(d)] = float(1000 * np.median(elapsed))
    finally:
        net.passes = baseline
    return rows


def collect(net, source, stop, *, batch=BATCH, depths=DEPTHS):
    total = len(source[0])
    batches = []
    for start in range(0, total, batch):
        stop()
        pred, conf, value, change, valid = traversal(net, *inputs(source, start, batch), depths)
        mx.eval(pred, conf, value, change, valid)
        rows = [np.asarray(m) for m in (pred, conf, value, change)]
        if (not valid.item() or not all(np.isfinite(m).all() for m in rows)
                or (rows[0] >= source[-1][None, start:start+batch]).any()):
            raise ValueError(f"Invalid predictions at {start}")
        batches.append(rows)
        if len(batches) % 32 == 0:
            print(f"  {start+batch}/{total} positions", flush=True)
    return [np.concatenate(t, axis=1) for t in zip(*batches)]


def transitions(before, after):
    gained = int((~before & after).sum())
    lost = int((before & ~after).sum())
    return dict(gained=gained, lost=lost, net=gained-lost)


def longer(rows):
    """Minimum sum of competition ranks for the two panels, then shortest."""
    candidates = [r for r in rows if r["depth"] > 4]
    def ranking(r):
        rank = sum(v[k] > r[k] for v in candidates for k in ("solved", "hits"))
        return rank, r["depth"]
    return min(candidates, key=ranking)["depth"]


def analyze(data, outputs, timing, depths=DEPTHS):
    ordinary, cache, l1 = data
    (p, c, v, changes), (moves, _, _, _) = outputs
    scores = ordinary["score"]
    hits = scores[np.arange(len(scores)), p] == scores.max(1)
    solved = np.array([cache.grade(x, return_solved=True)["solved_flags"] for x in moves])
    turns = np.diff(np.r_[cache.starts, len(cache.count)])
    masks = [turns == i for i in (1, 2, 3)] + [turns >= 4]
    rows = []
    for i, d in enumerate(depths):
        j = depths.index(2)
        prior = max(0, i-1)
        alternate = 0
        if d >= 4 and d <= 16:
            alternate = int(((p[i] == p[i-2]) & (p[i-1] == p[i-3]) & (p[i] != p[i-1])).sum())
        rows.append(dict(depth=d, hits=int(hits[i].sum()), solved=int(solved[i].sum()),
                         missed_by_l1=int((solved[i] & ~l1).sum()),
                         by_length=[int(solved[i, m].sum()) for m in masks],
                         vs_two=transitions(solved[j], solved[i]),
                         vs_previous=transitions(solved[prior], solved[i]),
                         previous=depths[prior], changed=int((p[i] != p[prior]).sum()),
                         alternating=alternate if 4 <= d <= 16 else None,
                         confidence=float(c[i].mean()), mean_value=float(v[i].mean()),
                         lag1=float(changes[i, :, 0].mean()) if d > 1 else None,
                         lag2=float(changes[i, :, 1].mean()) if d > 2 else None,
                         state_rms=float(changes[i, :, 2].mean()), latency_ms=timing[str(d)]))
    return rows, dict(pred=p, confidence=c, value=v, delta=changes, hits=hits,
                      puzzle_moves=moves, solved=solved, l1=l1, turns=turns)


def run(path, folder, data, stop):
    stop()
    folder.mkdir(exist_ok=True, parents=True)
    plan = dict(**v66.identity(path), code=digest(Path(__file__)), depths=list(DEPTHS),
                batch=BATCH, mlx=mx.__version__, device=str(mx.default_device()),
                ordinary=v66.cases.SOURCES[v66.cases.DEV], puzzles=v66.PIN)
    save(folder/"plan.json", plan)
    stats, table = folder/"summary.json", folder/"cases.npz"
    if stats.exists():
        row = read(stats)
        if row["plan"] != digest(folder/"plan.json") or digest(table) != row["data"]:
            raise ValueError("Broken sweep receipt")
        return row
    dev, puzzles, _ = data
    boards = (dev["x"], dev["aux"], dev["m"], dev["count"])
    tests = (puzzles.pieces, puzzles.aux, puzzles.moves, puzzles.count)
    net = v66.at_depth(path, 2)
    print("Checking independent exits", folder.name, flush=True)
    start = monotonic()
    timing = time_and_verify(net, inputs(boards, 0, 16), stop)
    print("Verified all exits", folder.name, round(monotonic()-start, 1), "seconds", flush=True)
    out = [collect(net, batch, stop) for batch in (boards, tests)]
    rows, arrays = analyze(data, out, timing)
    with table.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **arrays)
    table.with_suffix(".tmp").replace(table)
    record = dict(plan=digest(folder/"plan.json"), data=digest(table), rows=rows,
                  seconds=monotonic()-start, longer=longer(rows),
                  totals=dict(boards=len(dev["x"]), puzzles=len(puzzles.names),
                              teachers_missed=int((~arrays["l1"]).sum()),
                              length=np.bincount(np.minimum(arrays["turns"], 4))[1:].tolist()))
    save(stats, record)
    print(folder.name, [(r["depth"], r["solved"]) for r in rows], flush=True)
    return record


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("--work", type=Path, default=v66.WORK)
    parse.add_argument("--players", nargs="+", choices=tuple(v66.PLAYERS), default=list(v66.PLAYERS))
    args = parse.parse_args()
    work = args.work.resolve()
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(1 << 30)
    data = v66.panel_data(work)
    for name in args.players:
        run(v66.player(work, name), work/"v66/sweep"/name, data, lambda: v66.guard(work))


if __name__ == "__main__":
    main()
