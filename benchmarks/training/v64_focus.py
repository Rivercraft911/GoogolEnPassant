"""Strengthen the preference already present in the blend at fixed total moved mass."""

import argparse
from functools import partial
from pathlib import Path
from time import monotonic

import mlx.core as mx
import numpy as np

from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import rev2_prefix, rev2_scale_pair
from benchmarks.training import v64_depth as depth, v64_scale as scale
from benchmarks.training.rev2_confirm import trainer_lock


ARMS = ("focus", "uniform")
WEIGHT = .5


def adjust(q, teacher, arm):
    """Use only the original teacher and mixed probabilities. Never change the preferred move."""
    if (arm not in ARMS or q.ndim != 2 or teacher.shape != q.shape or not q.size
            or q.dtype != np.float32 or not np.isfinite(q).all() or not np.isfinite(teacher).all()
            or min(q.min(), teacher.min()) < 0
            or not all(np.allclose(x.sum(1), 1, rtol=0, atol=1e-5) for x in (q, teacher))):
        raise ValueError("Invalid target or treatment")
    idx = np.arange(len(q))
    preferred = q.argmax(1)
    different = preferred != teacher.argmax(1)
    residual = np.maximum(0., 1.-q[idx, preferred].astype(np.float64))
    total = float(residual.sum())
    amount = float(WEIGHT*residual[different].sum())
    common = amount/total if total else 0.
    alpha = different.astype(np.float32)*WEIGHT if arm == "focus" else np.float32(common)
    out = q*(1.-alpha.reshape(-1, 1))
    out[idx, preferred] += alpha
    moved = float(np.abs(out-q).sum(dtype=np.float64)/2)
    if (out.dtype != q.dtype or not np.array_equal(out.argmax(1), preferred)
            or not np.allclose(out.sum(1), 1., rtol=0, atol=1e-5)
            or not np.isclose(moved, amount, atol=.005, rtol=5e-7)):
        raise ValueError("Changed preferred move, probability sum or mass")
    return out, dict(arm=arm, disagreements=int(different.sum()), rows=len(q),
                     coefficient=WEIGHT if arm == "focus" else common, target=amount, moved=moved)


def edit(arm, path, arrays):
    start = monotonic()
    with np.load(path, allow_pickle=False) as original:
        changed, stats = adjust(np.asarray(arrays[4]), original["teacher"], arm)
    arrays[4] = mx.array(changed)
    mx.eval(arrays[4])
    return dict(**stats, seconds=monotonic()-start)


def schedule(source, arm):
    if (arm not in ARMS or source["variant"] != "echo" or source["passes"] != 2
            or rev2_prefix._split(source) != source["prefix_blocks"]):
        raise ValueError("Unexpected original policy or decay")
    spec = source.copy()
    cut = spec.pop("prefix_blocks")
    return dict(spec, arm=arm, emphasis=WEIGHT, unmodified_blocks=cut)


def validate(spec, curve, control):
    rev2_prefix._cursor(spec, curve, lambda: None)
    cut = spec["unmodified_blocks"]
    if (curve[:cut] != [dict(row, passes=2) for row in control[:cut]]
            or any(a["order"] != b["order"] for a, b in zip(curve, control[:len(curve)], strict=True))):
        raise ValueError("Different inherited state or row order")
    for i, row in enumerate(curve[cut:], cut):
        t = row["adjustment"]
        if (row["passes"] != 2 or not np.isfinite(row["mean_batch_loss"]).all()
                or t["arm"] != spec["arm"] or t["rows"] != spec["shards"][i]["rows"]
                or not 0 <= t["disagreements"] <= t["rows"] or not 0 <= t["coefficient"] <= WEIGHT
                or (spec["arm"] == "focus" and t["coefficient"] != WEIGHT)
                or not 0 < t["seconds"] < np.inf or not 0 < row["train_s"] < np.inf
                or not 0 <= t["target"] <= WEIGHT*t["disagreements"]
                or not np.isclose(t["moved"], t["target"], atol=.005, rtol=5e-7)):
            raise ValueError("Changed emphasis, training time or depth")


def matched(curves, cut):
    a, b = (curves[k][cut:] for k in ARMS)
    if not a or curves["focus"][:cut] != curves["uniform"][:cut]:
        raise ValueError("Missing treatment or different prefix")
    for x, y in zip(a, b, strict=True):
        left, right = x["adjustment"], y["adjustment"]
        if (left["arm"] != "focus" or right["arm"] != "uniform" or x["order"] != y["order"]
                or any(left[k] != right[k] for k in ("rows", "disagreements", "target"))
                or abs(left["moved"]-right["moved"]) > max(.01, 1e-6*left["target"])):
            raise ValueError("Unmatched target change")


def inputs(work):
    control, spec, source = depth.inputs(work)
    study = dict(**source, emphasis=WEIGHT, policy_code=digest(Path(__file__)))
    return control, spec, study


def run(work):
    root = work/"v64/focus"/str(depth.SEED)
    stop = partial(scale.guard, work, root)
    stop()
    control, source, study = inputs(work)
    if study["hardware"] != mx.device_info().get("device_name"):
        raise ValueError("Different hardware from the control")
    cache = work/"v63/scale-cache"
    rev2_scale_pair.verify_inputs(cache, control.sources["manifest"], scale.INDEX,
                                 control.sources["verification"], "metal", stop, blocks=20)
    root.mkdir(exist_ok=True, parents=True)
    save(root/"study.json", study)
    for arm in ARMS:
        spec = schedule(source, arm)
        depth.train(cache/"manifest20.json", root/arm, spec, control.weights.parent,
                    control.row["curve"], stop, spec["unmodified_blocks"], validate,
                    policy=partial(edit, arm))
    matched({a: read(root/a/"model.json")["curve"] for a in ARMS}, source["prefix_blocks"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    work = args.work.resolve()
    print("Matched Book targets", ARMS, "seed", depth.SEED, flush=True)
    if args.execute:
        with trainer_lock(work):
            mx.set_default_device(mx.gpu)
            mx.set_cache_limit(550*2**20)
            run(work)


if __name__ == "__main__":
    main()
