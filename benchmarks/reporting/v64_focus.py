"""Evaluate two equal-mass policy adjustments against unmodified 10M Book."""

import argparse
from itertools import combinations
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_endpoints as dev, v64_quality as judge
from benchmarks.evaluation.rev2_league import opening_book
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.evaluation.v64_correct import BUDGETS
from benchmarks.reporting import v64_depth, v64_quality, v64_variants
from benchmarks.training import v64_focus as study
from benchmarks.training.v64_depth import SEED


BASE = "933eb26eae20ae780b952eee4bbde23007e5a6c7e7dc6856470d6a23d0729952"


def restore(work, slots, panel, stop):
    """Load only the original seven policies' actions with checksummed grades."""
    cache = work/"v64/scale-eval"
    source = read(check(cache/f"book-{SEED}-quality-10m.json", BASE))
    prior = source["receipts"]["10"]
    folder = cache/"quality"/f"{SEED}-10m"
    plan = read(check(folder/"players.json", prior["players"]))
    choices = {k: np.array(v) for k, v in plan["slots"].items()}
    if (panel != source["panel"] or panel != plan["panel"]
            or any(not np.array_equal(slots[k], choices[old]) for k, old in
                   (("control", "10"), ("l1", "l1"), ("archive", "archive"), ("blend", "blend")))):
        raise ValueError("Different source players or policy choices")
    data = judge.boards(work)
    bank = [{} for _ in data["x"]]
    receipt = judge.extend(work, folder, data, bank, plan, choices, {}, stop, execute=False)
    if receipt != prior:
        raise ValueError("Original move grades differ")
    return data, bank, {"10": prior}


def changes(slots, grades):
    same = slots["blend"] == slots["l1"]
    masks = {"all": np.ones(len(same), bool), "same": same, "different": ~same}
    players = (*study.ARMS, "control")
    counts = {}
    for key in players:
        move = slots[key][~same]
        a = int((move == slots["l1"][~same]).sum())
        b = int((move == slots["blend"][~same]).sum())
        counts[key] = dict(l1=a, blend=b, other=len(move)-a-b)
    contrasts = {}
    for a, b in combinations(players, 2):
        delta = grades[a]-grades[b]
        if delta[slots[a] == slots[b]].any():
            raise ValueError("Different grade for the same move")
        rows = {k: v64_quality.paired(delta[v, 1]) for k, v in masks.items()}
        rows["shallow"] = v64_quality.paired(delta[:, 0])
        contrasts[a+"-"+b] = rows
    return dict(choices_on_disagreements=counts, effects=contrasts)


def decisions(work, root, fits, slots, panel, stop, execute):
    data, bank, receipts = restore(work, slots, panel, stop)
    for arm in study.ARMS:
        plan = dict(source=BASE, player=fits[arm].identity(), panel=panel, slots={arm: slots[arm].tolist()})
        receipts[arm] = judge.extend(work, root/"grades"/arm, data, bank, plan, {arm: slots[arm]},
                                     receipts, stop, execute=execute)
    outcomes = changes(slots, judge.join(bank, slots))
    if outcomes["effects"]["focus-uniform"]["different"]["n"] != 1663:
        raise ValueError("Different disagreement group")
    return dict(**outcomes, receipts=receipts, base=BASE, draws=v64_quality.DRAWS,
                bootstrap=v64_quality.BOOT, nodes=list(BUDGETS))


def time_cost(curve, cut):
    rows = curve[cut:]
    edits = [r["adjustment"] for r in rows]
    return dict(new_visits=sum(r["rows"] for r in edits),
                disagreements=sum(r["disagreements"] for r in edits),
                mass=sum(r["moved"] for r in edits), preparation_s=sum(r["seconds"] for r in edits),
                train_s=sum(r["train_s"] for r in rows), edits=edits)


def run(work, execute):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work/"v64/focus"/str(SEED)

    def stop():
        study.scale.guard(work, root)
        dev.guard(work)

    stop()
    control, source, design = study.inputs(work)
    if read(root/"study.json") != design:
        raise ValueError("Different training recipe or control")
    fits = {"control": control}
    for arm in study.ARMS:
        fits[arm] = v64_depth.player(root/arm, study.schedule(source, arm), control.row["curve"],
                                    validate=study.validate)
    curves = {k: fits[k].row["curve"] for k in study.ARMS}
    study.matched(curves, source["prefix_blocks"])
    costs = {k: time_cost(curve, source["prefix_blocks"]) for k, curve in curves.items()}
    slots = {}
    result = v64_variants.evaluate(work, SEED, fits, stop, "policy", choices=slots)
    starts, stamp, families = opening_book(work, "final")
    if stamp != result["games"]["openings"]:
        raise ValueError("Different starts")
    folder = work/f"v64/scale-eval/matches/{SEED}/policy-focus-vs-uniform"
    a, b = (fits[k] for k in study.ARMS)
    dev.play(a.weights, b.weights, starts, folder, stop)
    direct, _ = dev.verify(folder, check(starts, stamp), folder/"pooled", a, b, families, stop)
    grades = decisions(work, root, fits, slots, result["panel"], stop, execute)
    stop()
    return dict(**result, study=digest(root/"study.json"), costs=costs,
                focus_vs_uniform=direct, moves=grades)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--execute", action="store_true", help="Score missing actions with the offline judge")
    args = p.parse_args()
    work = args.work.resolve()
    report = run(work, args.execute)
    path = work/f"v64/scale-eval/book-{SEED}-focus.json"
    save(path, report)
    print(path, digest(path))


if __name__ == "__main__":
    main()
