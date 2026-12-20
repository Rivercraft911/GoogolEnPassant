"""Exploratory check of preference changes on trained cases and different decisions."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.data.v64_correct import cpu, guard, load, root, store
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.v64_correct_checks import player
from benchmarks.reporting.v64_correct import contrast, decision_scores, names
from benchmarks.training.v64_correct import ARMS, EDITS, PANEL, SEEDS


def preference(logits, teacher, alternate):
    rows = np.arange(len(logits))
    if (teacher == alternate).any() or not np.isfinite(logits).all():
        raise ValueError("Expected distinct legal moves on every selected board")
    shift = logits.astype(np.float64) - logits.max(1, keepdims=True)
    policy = np.exp(shift)
    policy /= policy.sum(1, keepdims=True)
    winner = logits.argmax(1)
    return dict(log_odds=shift[rows, alternate]-shift[rows, teacher],
                prob_alternate=policy[rows, alternate], prob_teacher=policy[rows, teacher],
                chose_alternate=winner == alternate, chose_teacher=winner == teacher)


def residual(values, eligible):
    """Where does the probability taken from the shared favorite go?"""
    remaining = 1. - values["prob_teacher"][eligible]
    alternative = values["prob_alternate"][eligible]
    if np.any(remaining <= 0) or np.any(remaining + 1e-12 < alternative):
        raise ValueError("Invalid mass outside the shared move")
    other_wins = ~(values["chose_alternate"] | values["chose_teacher"])
    return dict(prob_others=remaining-alternative, conditional_alternate=alternative/remaining,
                chose_other=other_wins[eligible])


def difficulty(log_odds, points, moves):
    """Split shared choices by the frozen model's relative preference before the edit."""
    if np.any(log_odds > 0) or not np.array_equal(moves["parent"], moves["teacher"]):
        raise ValueError("Expected shared choices by the parent and L1")
    result = {}
    ratio = np.exp(log_odds)
    gap = points["archive"]-points["parent"]
    errors = np.rint(gap*2000) >= 200
    for label, mask in (("close", ratio >= .8), ("middle", (.5 <= ratio) & (ratio < .8)),
                        ("far", ratio < .5)):
        details = dict(boards=int(mask.sum()), parent_errors=int((errors & mask).sum()),
                       sum_archive_gain=float(gap[mask].sum()))
        for arm in ARMS:
            ids = names(arm)
            chosen = np.stack([moves[k] for k in ids])
            scores = np.stack([points[k] for k in ids])
            after = np.rint((points["archive"]-scores)*2000) >= 200
            details[arm] = dict(
                selected=int(((chosen == moves["archive"]) & mask).sum()),
                other=int(((chosen != moves["archive"]) & (chosen != moves["parent"]) & mask).sum()),
                repaired=int((errors & ~after & mask).sum()), added=int((~errors & after & mask).sum()),
                sum_gain=float((scores-points["parent"])[:, mask].sum()))
        result[label] = details
    return result


def measure(work, broad, roster):
    from benchmarks.training.rev2 import load_model
    from benchmarks.training.rev2_adapt import predict

    folder = root(work, broad)
    directories = [folder/"train.npz", folder/"eval.npz"]
    features = {}
    for path, n in zip(directories, (EDITS, PANEL[0]), strict=True):
        rows = load(path)
        for k in ("x", "aux", "m", "legal", "teacher", "score"):
            features.setdefault(k, []).append(rows[k][:n])
    data = {k: np.concatenate(v) for k, v in features.items()}
    for k in ("x", "aux", "m"):
        data[k] = data[k].astype(np.int32)
    teacher = data["teacher"].argmax(1)
    alt = data["score"].argmax(1)
    cache = folder/"mechanism"
    cache.mkdir(exist_ok=True)
    for name, path in roster.items():
        guard(work)
        out = cache/f"{name}.npz"
        spec = dict(weight=digest(path), data=[digest(p) for p in directories])
        if out.with_suffix(".json").exists():
            report = read(out.with_suffix(".json"))
            if any(report[k] != v for k, v in spec.items()) or digest(out) != report["sha256"]:
                raise ValueError("Changed mechanism inputs")
            continue
        logits = predict(load_model(path), data, check=lambda: guard(work))
        values = preference(logits, teacher, alt)
        if name == "parent" and not values["chose_teacher"].all():
            raise ValueError("The frozen model did not reproduce the shared choices")
        store(out, values, spec)
        print(name, "recorded", len(logits), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--broad", action="store_true")
    p.add_argument("--ready", action="store_true", help="Process available models without grading the trial")
    args = p.parse_args()
    work, broad = args.work, args.broad
    cpu()
    guard(work)
    folder = root(work, broad)
    cohort = {"parent": player(work, "parent")}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            if not args.ready or (folder/"models"/name/"model.json").exists():
                cohort[name] = player(work, arm, seed, broad=broad)
    measure(work, broad, cohort)
    if args.ready:
        return
    raw = {name: load(folder/f"mechanism/{name}.npz") for name in cohort}
    result = {}
    for subset, ids in (("train", slice(0, EDITS)), ("development", slice(EDITS, None))):
        result[subset] = {k: contrast({name: v[k][ids] for name, v in raw.items()})
                          for k in raw["parent"]}
        file = "train.npz" if subset == "train" else "eval.npz"
        n = result[subset]["log_odds"]["n"]
        multiple = load(folder/file)["legal"][:n].sum(1) >= 3
        chosen = {name: residual({k: v[ids] for k, v in record.items()}, multiple)
                  for name, record in raw.items()}
        result[subset]["three_or_more_moves"] = {
            k: contrast({name: v[k] for name, v in chosen.items()}) for k in chosen["parent"]}
    points, moves = decision_scores(work, cohort, broad=broad)
    shared = [{k: v[:PANEL[0]] for k, v in data.items()} for data in (points, moves)]
    result["difficulty"] = difficulty(raw["parent"]["log_odds"][EDITS:], *shared)
    report = dict(weights={name: digest(p) for name, p in cohort.items()},
                  grades=digest(folder/"eval-grades/verified.json"), **result)
    save(folder/"mechanism.json", report)
    for subset in ("train", "development"):
        print(subset, result[subset]["log_odds"]["versus"]["unedited"])


if __name__ == "__main__":
    main()
