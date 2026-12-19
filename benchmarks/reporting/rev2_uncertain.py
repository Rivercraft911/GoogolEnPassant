"""Would a third pass help when the two best legal moves are close? Offline development test."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import puzzle_cache, rev2_dev_checks as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.models.rev2 import _BoardReadout
from benchmarks.reporting import rev2_passes
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.training.rev2 import load_model
from benchmarks.training.split_qkv import _block
from gep.models.backbone import sightlines
from gep.models.echo import EchoModel
from gep.training.core import labeled


PLAN = "174d927dbbfd3103da62467c8e2713bbf965b7a83c48994141d70ffd8b5bc093"
BASE = "5038bc094e3b099189febb1c4c4c01181c6407ba7c5b41b189d5a89cc39ca5c7"
ODDS = 2


def readouts(model, x, aux, moves, legal):
    """Take two readings along one recurrent trajectory, using the same move head each time."""
    if len(model.blocks) != 4 or model.passes != 2:
        raise ValueError("Expected a two-pass Echo model")
    state = model.piece(x) + model.square
    state = state + (model.castle(aux[:, 0]) + model.ep(aux[:, 1]))[:, None]
    state = state.astype(model.blocks[0].qkv.weight.dtype)
    masks = sightlines(x).astype(state.dtype)

    def bias(mix):
        return model._relative(model.templates(mix[..., :16])) + mix[..., 16:] @ masks

    logits = []
    for i in range(3):
        for block in model.blocks:
            state = _block(block, state, bias)
        if i >= 1:
            head = _BoardReadout(model, state)
            logits.append(EchoModel.__call__(head, x, aux, moves, legal)[0])
    return tuple(logits)


def choices(ordinary, deeper, legal):
    """Compare probabilities through their log ratio. Never use the target to choose depth."""
    a, b = (np.asarray(x, dtype=np.float64) for x in (ordinary, deeper))
    mask = np.asarray(legal)
    if (mask.dtype != np.bool_ or mask.ndim != 2 or a.shape != b.shape or a.shape != mask.shape
            or not mask.any(axis=1).all() or not np.isfinite(a[mask]).all() or not np.isfinite(b[mask]).all()):
        raise ValueError("Expected finite logits for all legal moves")
    a, b = (np.where(mask, s, -np.inf) for s in (a, b))
    runner = np.sort(a, axis=1)[:, -2] if a.shape[1] > 1 else -np.inf
    close = a.max(1) - runner < np.log(ODDS)
    base, extra = a.argmax(1), b.argmax(1)
    return dict(two=base, three=extra, when_close=np.where(close, extra, base),
                mean_logits=(a+b).argmax(1)), close


def collect(model, batches, guard):
    picks, tests = [], []
    for args in batches:
        guard()
        a, b = readouts(model, *args)
        if not picks:
            for i, values in ((2, a), (3, b)):
                direct = rev2_passes.override(model, i, lambda m: m(*args)[0])
                np.testing.assert_array_equal(np.asarray(values), np.asarray(direct))
        records, close = choices(a, b, args[-1])
        picks.append(records)
        tests.append(close)
    return {k: np.concatenate([p[k] for p in picks]) for k in picks[0]}, np.concatenate(tests)


def puzzle_batches(data):
    for start in range(0, len(data.count), 128):
        s = slice(start, start+128)
        width = int(data.count[s].max())
        yield (mx.array(data.pieces[s], mx.int32), mx.array(data.aux[s], mx.int32),
               mx.array(data.moves[s, :width], mx.int32), mx.array(np.arange(width) < data.count[s, None]))


def summarize(records, reference, metric):
    solved = {k: np.stack([r[k] for r, _ in records]) for k in records[0][0]}
    regular = solved["two"]
    close = np.stack([v for _, v in records])
    if len(regular) != 3 or regular.dtype != np.bool_ or close.dtype != np.bool_:
        raise ValueError("Expected all three fits")
    result = dict(decisions=int(close.size), close=int(close.sum()), cases=regular.shape[1],
                  baseline=regular.sum(1).tolist(), comparisons={})
    for depth, k in (("2", "two"), ("3", "three")):
        np.testing.assert_allclose(solved[k].mean(), reference[depth][metric]["candidate"], atol=1e-12, rtol=0)
    for k, flag in solved.items():
        if k == "two":
            continue
        delta = paired(flag, regular)
        result["comparisons"][k] = dict(**delta, gained=int((flag & ~regular).sum()),
                                        lost=int((regular & ~flag).sum()))
    return result


def run(work, guard):
    folder = work / "v63/passes"
    spec, paths, _ = rev2_passes.design(work)
    recorded = read(check(folder/"panels.json", BASE))
    if spec != read(check(folder/"plan.json", PLAN)) or recorded["plan"] != PLAN:
        raise ValueError("Wrong depth comparison")
    archive = check(work/dev.DEV, dev.SOURCES[dev.DEV])
    ordinary = labeled(archive)
    with np.load(archive, allow_pickle=False) as arrays:
        labels = arrays["score"]
    if len(labels) != 8192:
        raise ValueError("Different development boards")
    puzzles = puzzle_cache.load_puzzle_cache(work/dev.PUBLIC, folder/"cache", folder/"pins",
                                             expected_sha256=dev.SOURCES[dev.PUBLIC])
    if len(puzzles.starts) != 10000:
        raise ValueError("Different puzzle set")
    results = {}
    for size in rev2_passes.SIZES:
        lines, hits = [], []
        for path in paths[size]:
            guard()
            model = load_model(path)
            batches = ([x[i:i+128] for x in ordinary[:4]] for i in range(0, len(labels), 128))
            moves, close = collect(model, batches, guard)
            hits.append(({k: labels[np.arange(len(v)), v] == labels.max(1) for k, v in moves.items()}, close))
            moves, close = collect(model, puzzle_batches(puzzles), guard)
            lines.append(({k: puzzles.grade(v, return_solved=True)["solved_flags"] for k, v in moves.items()}, close))
            print(size, len(lines), "checked", flush=True)
        ref = recorded["results"][size]
        results[size] = dict(hits=summarize(hits, ref, "hits"), puzzles=summarize(lines, ref, "puzzles"))
    return dict(plan=PLAN, panels=BASE, code=digest(Path(__file__)), odds=ODDS, results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    work = p.parse_args().work.resolve()
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)

    def guard():
        if any((work/p/"STOP").exists() for p in ("v63/passes", "v63/control", "v27/control")):
            raise SystemExit("Stop requested")

    guard()
    result = run(work, guard)
    save(work/"v63/passes/uncertain.json", result)


if __name__ == "__main__":
    main()
