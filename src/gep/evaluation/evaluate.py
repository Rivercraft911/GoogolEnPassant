"""Calibrate on a development split or evaluate a frozen player on held-out positions."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from ..models.latent import policy_from_features
from ..play import load_player
from ..training.tactics import adjust, read_labels
from ..training.core import digest, labeled, save_json


CUTS = (0., 1., 2., 2.5, 3., 3.5, 4., 5., 6.)


def boards(data, labels):
    x, a, m, k, p, _ = labeled(data)
    with np.load(data, allow_pickle=False) as f:
        scores = f["score"]
    win, bad, _, use = read_labels(data, labels, np.asarray(k))
    return (x, a, m, k), (p, scores, bad, win, use)


def predict(player, inputs, *, calibrating=False, batch=256):
    """Return policy logits. For calibration also keep each raw tactical prediction."""
    @mx.compile
    def forward(x, a, moves, legal):
        if calibrating:
            features = player.base.features(x, a)
            z, _, _ = policy_from_features(player.base, features, moves, legal)
            attack, danger, _ = player.head.from_features(features, x, moves, legal)
            return z, attack, danger
        return (player(x, a, moves, legal)[0],)

    parts = []
    for i in range(0, len(inputs[0]), batch):
        result = forward(*[t[i:i + batch] for t in inputs])
        mx.eval(result)
        parts.append(result)
    return tuple(mx.concatenate(c) for c in zip(*parts))


def measure(logits, truth, reference=None):
    p, scores, bad, win, use = truth
    policy = np.asarray(logits)
    if not np.isfinite(policy).all():
        raise FloatingPointError("Non-finite policy")
    loss = mx.logsumexp(logits, axis=1) - mx.sum(p * logits, axis=1)
    row = np.arange(len(scores))
    chosen = policy.argmax(axis=1)
    best = scores.max(1)
    hit = scores[row, chosen] == best
    result = dict(n=len(chosen), hits=int(hit.sum()), ce=float(np.asarray(loss).mean(dtype=np.float64)),
                  can_mate=int(win.any(1).sum()), mated_opponent=int(win[row, chosen].sum()),
                  avoidable=int(use.sum()), allowed=int((bad[row, chosen] & use).sum()))
    if reference is not None:
        old = scores[row, reference] == best
        result.update(changed=int((chosen != reference).sum()), gained=int((hit & ~old).sum()),
                      lost=int((old & ~hit).sum()))
    return result, chosen


def calibrate(player, inputs, truth):
    base, attack, danger = predict(player, inputs, calibrating=True)
    baseline, prev = measure(base, truth)
    trials = []
    for cut in CUTS:
        metrics, _ = measure(adjust(base, attack, danger, cut), truth, prev)
        ok = (metrics["hits"] >= baseline["hits"] and metrics["ce"] <= baseline["ce"]
              and metrics["changed"] <= .015 * baseline["n"])
        trials.append(dict(threshold=cut, passes=ok, **metrics))
    valid = [r for r in trials if r["passes"]]
    choice = max(valid, key=lambda r: (r["mated_opponent"] - r["allowed"], r["threshold"])) if valid else None
    return dict(threshold=choice["threshold"] if choice else 3., passed=bool(choice),
                baseline=baseline, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "labels", "base"):
        parser.add_argument("--" + field, required=True, type=Path)
    head = parser.add_mutually_exclusive_group()
    head.add_argument("--peer", type=Path)
    head.add_argument("--dual", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--threshold", type=float)
    mode.add_argument("--calibrate", action="store_true", help="Use only with calibration data and --dual")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.calibrate and not args.dual:
        parser.error("Calibration needs --dual")
    model = load_player(args.base, args.peer, args.dual, 0. if args.calibrate else args.threshold)
    inputs, truth = boards(args.data, args.labels)
    if args.calibrate:
        report = calibrate(model, inputs, truth)
    else:
        previous = None
        if args.peer or args.dual:
            previous = np.asarray(predict(model.base, inputs)[0]).argmax(1)
        report, _ = measure(predict(model, inputs)[0], truth, previous)
    report["sha256"] = {name: digest(path) for name, path in vars(args).items()
                        if isinstance(path, Path) and name != "out"}
    if args.out:
        save_json(args.out, report)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
