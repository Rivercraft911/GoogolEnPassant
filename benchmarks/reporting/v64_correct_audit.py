"""Measure how often Book and L1 share a move contradicted by two budget checks."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.data.v64_correct import BASE, GROUPS, SEED, cpu, guard, load, root
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.v64_correct import BUDGETS, STOCKFISH, from_slot, verified


def interval(values, draws=20_000):
    """Condition on this player and resample whole positions. One row per family."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    means = []
    for start in range(0, draws, 256):
        size = min(256, draws-start)
        means.extend(rng.choice(values, (size, len(values)), replace=True).mean(1))
    return np.percentile(means, [2.5, 97.5]).tolist()


def score(grade):
    if grade["nodes"] == 0:
        if grade.get("reason") and grade["points"] in (0., .5, 1.):
            return grade["points"]
        raise ValueError("Invalid terminal result")
    w, d, l = [grade[k] for k in ("wins", "draws", "losses")]
    if min(w, d, l) < 0 or w+d+l != 1000 or grade["points"] != (w+.5*d)/1000:
        raise ValueError("Engine expected points disagree with WDL")
    return grade["points"]


def measured(work, shard):
    """Reassociate every outcome with its original sample and candidate slots."""
    cpu()
    from benchmarks.reporting.rev2_scale_labels import rebuild

    path = root(work)/f"samples/{shard:03d}.npz"
    data = load(path)
    out = root(work)/f"grades/{shard:03d}"
    spec, rows = verified(out)
    expected = dict(shard=shard, sample=digest(path), parent=BASE,
                    proposal=(shard == 0), budgets=list(BUDGETS))
    if any(spec.get(k) != v for k, v in expected.items()):
        raise ValueError("Wrong sample or judge")
    slots = dict(teacher=data["teacher"].argmax(1), archive=data["score"].argmax(1),
                 book=data["book"])
    selected = np.ones(len(data["x"]), bool) if shard == 0 else (
        data["persistent"] & ~data["seen"] & (slots["book"] == slots["teacher"]))
    ids = np.flatnonzero(selected)
    np.testing.assert_array_equal(spec["ids"], ids)
    if len(np.unique(data["family"])) != len(data["family"]):
        raise ValueError("Repeated placement family")
    points = {name: np.full((len(data["x"]), 2), np.nan) for name in (*slots, "proposal")}
    for i, row in zip(ids, rows, strict=True):
        if i % 64 == 0:
            guard(work)
        board = rebuild(data["x"][i], data["aux"][i])
        expected = {name: from_slot(data, i, int(seq[i]), board).uci() for name, seq in slots.items()}
        if shard == 0 and data["uniform"][i]:
            expected["proposal"] = board.parse_uci(row["choices"]["proposal"]).uci()
        if (row["index"] != i or row["row"] != data["source_row"][i]
                or row["choices"] != expected or set(expected.values()) != set(row["grades"])):
            raise ValueError("Different board or proposal")
        for name, uci in expected.items():
            points[name][i] = [score(g) for g in row["grades"][uci]]
    return data, points


def stable(delta):
    # WDL outputs are exact half-permille increments. Avoid floating point 0.09999.
    return (np.rint(2000*delta) >= 200).all(axis=1)


def summary(delta, *, bootstrap=False):
    low, high = delta.T
    result = dict(n=len(delta), mean4096=float(low.mean()), mean16384=float(high.mean()),
                  better=int((high > 0).sum()), worse=int((high < 0).sum()),
                  ties=int((high == 0).sum()), opposite_sign=int((low*high < 0).sum()),
                  both_at_least_10pp=int(stable(delta).sum()),
                  first_at_least_10pp=int((np.rint(low*2000) >= 200).sum()),
                  first_10pp_reversed=int(((np.rint(low*2000) >= 200) & (high < 0)).sum()))
    if bootstrap:
        result["ci95_16384"] = interval(high)
    return result


def audit(work):
    samples, panels = {}, {}
    for shard in (0, 1):
        guard(work)
        data, points = measured(work, shard)
        t, a = data["teacher"].argmax(1), data["score"].argmax(1)
        rows = np.arange(len(t))
        margin = np.partition(data["teacher"], -2, axis=1)[:, -1] - np.partition(
            data["teacher"], -2, axis=1)[:, -2]
        locked = margin > .25
        if ((data["target"].argmax(1) != t) & locked).any():
            raise ValueError("Teacher margin did not protect the top choice")
        shared = data["persistent"] & (t == data["book"])
        unseen = shared & ~data["seen"]
        all_delta = points["archive"] - points["teacher"]
        shifted = data["target"][rows, t] - data["target"][rows, a]
        confirmed = stable(all_delta) & unseen
        info = read(root(work)/f"samples/{shard:03d}.json")
        samples[str(shard)] = dict(**info, verified=digest(root(work)/f"grades/{shard:03d}/verified.json"),
                                   margin_over_25=int((data["persistent"] & locked).sum()),
                                   eligible=int(confirmed.sum()), locked_eligible=int((confirmed & locked).sum()),
                                   moved_mass=float(shifted[confirmed].sum(dtype=np.float64)),
                                   mass_per_500k=float(shifted[confirmed].sum(dtype=np.float64)/500_000))
        groups = dict(shared_unseen=unseen, shared_unseen_late=unseen & data["late"],
                      shared_unseen_other=unseen & ~data["late"])
        if shard == 0:
            groups.update({name: data[name] for name in GROUPS})
            groups.update(shared=shared, shared_seen=shared & data["seen"])
        checks = {name: summary(all_delta[mask], bootstrap=name in ("shared_unseen", "shared"))
                  for name, mask in groups.items() if mask.any()}
        if shard == 0:
            uniform = data["uniform"]
            checks["archive_vs_book_persistent"] = summary(
                (points["archive"] - points["book"])[data["persistent"]])
            checks["proposal_vs_book_uniform"] = summary(
                (points["proposal"] - points["book"])[uniform], bootstrap=True)
            checks["proposal_vs_teacher_uniform"] = summary(
                (points["proposal"] - points["teacher"])[uniform])
            # Apply the archive alternative only to the shared persistent choices.
            # Everything else, including unscored cases, gets zero change.
            effects = np.zeros(500_000, dtype=np.float64)
            effects[data["source_row"][shared]] = all_delta[shared, 1]
            checks["signed_change_per_100_shard_rows"] = 100*float(effects.mean())
        panels[str(shard)] = checks
    advance = all(panels[str(i)]["shared_unseen"]["ci95_16384"][0] > 0
                  and samples[str(i)]["eligible"] >= 128 for i in (0, 1))
    return dict(seed=SEED, parent=BASE, judge=STOCKFISH, samples=samples, panels=panels,
                budgets=list(BUDGETS), advance=advance)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    cpu()
    result = audit(args.work)
    save(root(args.work)/"audit.json", result)
    print("Pilot supported", result["advance"])
    for k, v in result["panels"].items():
        print(k, v["shared_unseen"])


if __name__ == "__main__":
    main()
