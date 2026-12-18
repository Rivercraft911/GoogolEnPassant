"""Describe both teachers on aligned archive labels. No games, no optimization."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_labels import bind, unpack, validate
from benchmarks.data.rev2_sprint import MANIFEST
from benchmarks.evaluation.rev2_matches import digest, read, save


def support(l1, large, scores, pieces, legal):
    """Keep unobserved moves separate from disagreements with comparable archive scores."""
    for probs in (l1, large):
        validate(probs, legal)
    if (not np.isfinite(scores).all() or scores.shape != legal.shape or np.any(scores > 1.)
            or np.any((scores != -1) & ((scores < 0) | ~legal)) or not np.all(scores.max(1) >= 0)):
        raise ValueError("Invalid archive support")
    which = np.arange(len(l1))
    gap = scores.max(1)
    known = scores >= 0
    late = (pieces != 0).sum(1) <= 12
    x, y = l1.argmax(1), large.argmax(1)
    first, second = scores[which, x], scores[which, y]
    different = x != y
    observed = different & (first >= 0) & (second >= 0)
    metrics = dict(legal=legal.sum(1), scored=known.sum(1), disagreements=different,
                   scored_both=observed, bt4_better=observed & (second > first),
                   bt4_worse=observed & (second < first), change=np.where(observed, second-first, 0.))
    for name, p, s in (("l1", l1, first), ("bt4", large, second)):
        metrics.update({name + "_unscored_top": s < 0,
                        name + "_unscored_mass": np.where(known, 0., p).sum(1),
                        name + "_entropy": -(p * np.log(np.maximum(p, 1e-38))).sum(1),
                        name + "_top_probability": p.max(1),
                        name + "_known_gap_over_10pp": (s >= 0) & ((gap - s) > .10)})
    return {key: Counter(rows=int(mask.sum()), **{k: float(v[mask].sum(dtype=np.float64))
                                                 for k, v in metrics.items()})
            for key, mask in (("late", late), ("other", ~late))}


def compare(work, cache):
    manifest = work / "v61/data/manifest20.json"
    shards = read(check(manifest, MANIFEST))["shards"]
    meta, keys = bind(cache, shards[:10])
    totals = {k: Counter() for k in ("all", "late", "other")}
    for item, key in zip(shards[:10], keys, strict=True):
        with np.load(check(manifest.parent / item["file"], item["sha256"]), allow_pickle=False) as src:
            legal = np.arange(80) < src["count"][:, None]
            if len(legal) != item["rows"]:
                raise ValueError("Missing source rows")
            rows = support(src["teacher"], unpack(key, legal), src["score"], src["x"], legal)
            for group, data in rows.items():
                totals[group].update(data)
                totals["all"].update(data)
            print("Verified", item["file"], totals["all"]["rows"], flush=True)
    return dict(archive=digest(manifest), **meta, totals=totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    save(args.out, compare(args.work, args.work / "v63/labels/5m/bt4.json"))
