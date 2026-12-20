"""Obtain one-time learning progress targets exclusively from the revised training pool."""

import argparse
from functools import partial
from pathlib import Path
from time import monotonic

import numpy as np

from benchmarks.data import v64_correct as cases
from benchmarks.data.rev2_cache import FIELDS, check
from benchmarks.evaluation.rev2_dev_checks import DEV, SOURCES
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read


PLAN = "ae19a0d8b6ea78211b170e8788ac26e0129840f556e589e1114526d84fdcbb2d"
SOURCE = "d7be4098faa09884ea6bfac15783b0bebe94202053c612da7fb7abce3aa46694"
SIZE, SHARD, SEED = 16_384, 17, 641146
BASE = Path(__file__).resolve().parents[1]/"results"


def guard(work):
    for folder in ("v63/control", "v63/scale-cache", "v64", "v64/priority"):
        if (work/folder/"STOP").exists():
            raise SystemExit("Stop requested")


def sample(work, rows):
    """Filter prior placements before sampling without replacement. Reject repeats."""
    index = cases.index(work)
    families = cases.families(rows["x"], rows["aux"])
    mask = ~cases.exposed(index, families)
    selected = np.random.default_rng(SEED).choice(np.flatnonzero(mask), SIZE, replace=False)
    if len(np.unique(families[selected])) != SIZE:
        raise ValueError("Repeated training family in selection")
    return selected, int(mask.sum())


def prior(work, mark):
    pin = read(check(BASE/"v63-size-plan.json", PLAN))["players"]["blunder"][str(mark)][0]
    folder = work/f"v61/runs/confirm/blunder-candidate-6211/at-{mark}000000"
    metadata = read(check(folder/"model.json", pin["metadata"]))
    if (metadata["seed"] != 6211 or metadata["params"] != 469142 or metadata["positions"] != mark*1_000_000
            or metadata["weights_sha256"] != pin["weights"] or metadata["passes"] != 2):
        raise ValueError("Unexpected Blunder snapshot")
    return check(folder/"model.safetensors", pin["weights"])


def train_sample(work, out, stop):
    from benchmarks.training.rev2 import load_model
    from benchmarks.training.scale_screen import evaluate
    from gep.training.core import labeled

    start = monotonic()
    path, sha = cases.source(work, SHARD)
    if sha != SOURCE:
        raise ValueError("Unexpected training source")
    with np.load(path, allow_pickle=False) as f:
        rows = {k: f[k] for k in (*FIELDS, "teacher")}
    stop()
    chosen, n = sample(work, rows)
    rows = {k: v[chosen] for k, v in rows.items()}
    ids = dict(source=SOURCE, prior=cases.ORIGINAL, shard=SHARD, seed=SEED, rows=SIZE, candidates=n)
    print("Selected", SIZE, "of", n, "fresh rows", flush=True)
    stop()
    import tempfile
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        data_file = Path(tmp)/"data.npz"
        np.savez(data_file, **rows)
        data = labeled(data_file)
    seconds, weights = {}, {}
    prepare = monotonic()-start
    for mark in (1, 5):
        stop()
        weights_path = prior(work, mark)
        weights[str(mark)] = digest(weights_path)
        model = load_model(weights_path)
        elapsed = monotonic()
        losses = []
        for i in range(0, SIZE, 1024):
            stop()
            cut = slice(i, i+1024)
            _, raw = evaluate(model, [x[cut] for x in data], rows["score"][cut], 128)
            losses.append(raw["loss"])
            if i % 4096 == 0:
                print(mark, "M", i+1024, round(monotonic()-elapsed, 2), "s", flush=True)
        rows[f"loss{mark}"] = np.concatenate(losses)
        seconds[str(mark)] = monotonic()-elapsed
    stop()
    cases.store(out, dict(**rows, selected=chosen),
                dict(**ids, code=digest(Path(__file__)), weights=weights, prepare_s=prepare,
                     device="cpu", inference_s=seconds))
    print("Saved", out, digest(out), seconds, flush=True)


def evaluation_sample(work, out, stop):
    from benchmarks.data.teacher_cache import compiled_teacher, legal_targets
    with np.load(check(work/DEV, SOURCES[DEV]), allow_pickle=False) as f:
        rows = {k: f[k] for k in FIELDS}
    predict = compiled_teacher(l1_long(check(work/"v23/kilroy/weights.safetensors", L1), square_logits=True))
    start = monotonic()
    teacher = legal_targets(predict, rows, batch=64, check=stop)
    cases.store(out, dict(teacher=teacher), dict(panel=SOURCES[DEV], teacher=L1, device="cpu", batch=64,
                                               seconds=monotonic()-start, code=digest(Path(__file__))))
    print("Saved", out, digest(out), flush=True)


def main():
    import mlx.core as mx
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    dest = work/"v64/priority"
    stop = partial(guard, work)
    stop()
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(384*2**20)
    dest.mkdir(parents=True, exist_ok=True)
    for key, make in (("sample", train_sample), ("evaluation", evaluation_sample)):
        stop()
        out = dest/(key+".npz")
        if not out.with_suffix(".json").exists():
            make(work, out, stop)
        else:
            row = read(out.with_suffix(".json"))
            if row["code"] != digest(Path(__file__)):
                raise ValueError("Changed sample code")
            check(out, row["sha256"])


if __name__ == "__main__":
    main()
