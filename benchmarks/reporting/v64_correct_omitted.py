"""Replicate the unscored-favorite observation on the independent uniform sample."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from benchmarks.data.v64_correct import BASE, cpu, guard, load, parent, root
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.v64_correct import BUDGETS, from_slot, run_grades, verified
from benchmarks.reporting.v64_correct_audit import interval, measured, score, stable
from benchmarks.training.v64_correct import PANEL


def opportunities(data, book, delta):
    """The filter cannot infer quality from a missing score. Only forced grades count."""
    rows = np.arange(len(book))
    teacher = data["teacher"].argmax(1)
    best = data["score"].argmax(1)
    value = data["score"][rows, teacher]
    shared = book == teacher
    missing = shared & (value < 0)
    large = shared & ~missing & (data["score"][rows, best] - value > .10)
    blend_keeps = data["target"].argmax(1) == teacher
    groups = dict(shared=shared, missing=missing, missing_kept=missing & blend_keeps,
                  missing_changed=missing & ~blend_keeps, large=large, narrow=large & blend_keeps,
                  large_changed=large & ~blend_keeps, remainder=shared & ~(missing | large),
                  broad=missing | large, broad_changed=(missing | large) & ~blend_keeps)
    wins, losses = stable(delta), stable(-delta)
    low, high = delta.T
    above = np.rint(low*2000) >= 200
    mass = .8*data["target"][rows, teacher]
    result = {}
    for name, keep in groups.items():
        accept = keep & wins
        n, edits, rechecks = int(keep.sum()), int(accept.sum()), int((keep & above).sum())
        shifted = float(mass[accept].sum(dtype=np.float64))
        nodes = 2*(n*BUDGETS[0] + rechecks*BUDGETS[1])
        result[name] = dict(rows=n, shallow_wins=rechecks, stable_wins=edits,
                            stable_losses=int((keep & losses).sum()),
                            first_win_reversed=int((keep & above & (high < 0)).sum()),
                            signed16384=float(high[keep].mean()) if n else None,
                            gain_per_100=100*float(high[keep].sum())/len(book),
                            ci95=interval(high[keep]) if n and name in ("missing", "broad") else None,
                            mass=shifted, mass_per_1000=1000*shifted/len(book),
                            edits_per_million=1e6*edits/len(book),
                            requested_nodes_per_edit=nodes/edits if edits and name in ("missing", "broad") else None)
    return dict(rows=len(book), groups=result)


def screen(work):
    from benchmarks.training.rev2 import load_model
    from benchmarks.training.rev2_adapt import predict
    from benchmarks.reporting.rev2_scale_labels import rebuild

    directory = root(work)/"omitted"
    path = root(work)/"eval.npz"
    guard(work)
    data = {k: v[PANEL[0]:] for k, v in load(path).items()}
    if len(np.unique(data["family"])) != PANEL[1]:
        raise ValueError("Expected a distinct uniform sample")
    features = {k: data[k].astype(np.int32) for k in ("x", "aux", "m")}
    features["legal"] = data["legal"]
    actions = predict(load_model(parent(work)), features, check=lambda: guard(work)).argmax(1)
    moves = dict(archive=data["score"].argmax(1), book=actions)
    start = monotonic()
    spec = dict(sample=digest(path), parent=BASE, offset=PANEL[0])
    run_grades(work, directory, spec, data, moves, list(range(PANEL[1])))
    print("Engine seconds this invocation", round(monotonic()-start, 1), flush=True)
    _, rows = verified(directory)
    delta = []
    for i, row in enumerate(rows):
        if i % 64 == 0:
            guard(work)
        board = rebuild(data["x"][i], data["aux"][i])
        names = {k: from_slot(data, i, int(v[i]), board).uci() for k, v in moves.items()}
        if row["choices"] != names or row["row"] != data["source_row"][i]:
            raise ValueError("Misaligned choice or sample")
        points = {k: np.array([score(g) for g in row["grades"][v]]) for k, v in names.items()}
        delta.append(points["archive"]-points["book"])
    return opportunities(data, actions, np.array(delta))


def run(work):
    cpu()
    guard(work)
    d, p = measured(work, 0)
    mask = d["uniform"]
    first = opportunities({k: v[mask] for k, v in d.items()}, d["book"][mask],
                          (p["archive"]-p["book"])[mask])
    discovery = first["groups"]
    if tuple(discovery[k]["stable_wins"] for k in ("shared", "missing", "narrow")) != (36, 22, 2):
        raise ValueError("Wrong discovery panel")
    fresh = screen(work)
    missing = fresh["groups"]["missing"]
    advance = (missing["stable_wins"] >= 32 and missing["ci95"][0] > 0
               and missing["stable_wins"] > 2*fresh["groups"]["narrow"]["stable_wins"])
    result = dict(discovery=first, replication=fresh, enough_labels=advance,
                  parent=BASE, sample=digest(root(work)/"eval.npz"),
                  verification=digest(root(work)/"omitted/verified.json"),
                  discovery_hash=read(root(work)/"audit.json")["samples"]["0"]["verified"])
    save(root(work)/"omitted.json", result)
    print("Supply check", advance, missing, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    run(parser.parse_args().work)
