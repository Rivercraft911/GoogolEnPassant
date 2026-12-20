"""Select only byte-identical alternatives for the frozen Metal label cache."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.data.teacher_cache import compiled_teacher, legal_targets
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, save
from benchmarks.models import v64_tile
from benchmarks.training.rev2_confirm import trainer_lock
from benchmarks.training.v64_scale import FIRST, guard
from benchmarks.training.v64_speed import differences, orders, summarize


def test(weights, path, stop):
    with np.load(path, allow_pickle=False) as data:
        rows = {k: data[k] for k in ("x", "aux", "m", "count", "teacher")}
    rng = np.random.default_rng(641123)
    ids = rng.permutation(BLOCK)
    tiny = np.concatenate([ids[:256], np.arange(BLOCK-32, BLOCK)])
    sample = {k: x[tiny] for k, x in rows.items()}

    def infer(net, batch):
        begin = perf_counter()
        pred = legal_targets(net, batch, batch=64, check=stop)
        sec = perf_counter() - begin
        return dict(**differences(batch["teacher"], pred), rate=len(pred)/sec, seconds=sec)

    def predictor(attention):
        return compiled_teacher(l1_long(weights, square_logits=True, attention=attention))

    reference = predictor(None)
    if not infer(reference, sample)["exact"]:
        raise ValueError("Could not reproduce the control")
    pilots, candidates = {}, dict(reference=reference)
    for product, value in (("none", False), ("none", True), ("ray", False),
                           ("query", False), ("query", True)):
        for blend in range(4):
            stop()
            name = f"{product}-{int(value)}-{blend}"
            net = predictor(partial(v64_tile.tile, product=product, value=value, blend=blend))
            trial = infer(net, sample)
            pilots[name] = trial
            print(name, trial, flush=True)
            if trial["exact"]:
                candidates[name] = net
                break

    rounds = []
    for i, names in enumerate(orders(list(candidates), 3)):
        batch = {k: x[ids[256+i*8192:256+(i+1)*8192]] for k, x in rows.items()}
        trial = {}
        for name in names:
            trial[name] = infer(candidates[name], batch)
            print(i, name, trial[name], flush=True)
        rounds.append(trial)
    summary = summarize(rounds)
    if not all(r["reference"]["exact"] for r in rounds):
        raise ValueError("Changed reference in timing run")
    # Require a repeated 5% margin to justify adding another production code path.
    eligible = [name for name in candidates if all(r[name]["exact"] for r in rounds)
                and min(summary[name]["paired_ratios"]) >= 1.05]
    full = {}
    winner = None
    for name in sorted(eligible, key=lambda k: -summary[k]["gain"]):
        full[name] = infer(candidates[name], rows)
        print("Block", name, full[name], flush=True)
        if full[name]["exact"]:
            winner = name
            break
    return dict(pilot_rows=len(tiny), trials=pilots, rows=8192, rounds=rounds, summary=summary,
                full=full, eligible=eligible, winner=winner, kernel=digest(Path(v64_tile.__file__)),
                runner=digest(Path(__file__)), hardware=mx.device_info().get("device_name"),
                source=FIRST, teacher=L1, reference_batch=64, mlx=mx.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    work, out = args.work.resolve(), args.out.resolve()
    stop = partial(guard, work, out.parent)
    stop()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with trainer_lock(work):
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(550*2**20)
        report = test(check(work/"v23/kilroy/weights.safetensors", L1),
                      check(work/"v63/scale-cache/shard000.npz", FIRST), stop)
    save(out, report)
    print("Selected", report["winner"], report["summary"], flush=True)


if __name__ == "__main__":
    main()
