"""Pair already graded full puzzle lines across compute, size and training comparisons."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.evaluation.rev2_dev_checks import stamp
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_recovery as recovery
from benchmarks.reporting.v64_endpoints import RESULTS
from benchmarks.reporting.v64_panels import COUNTS, cpu_protocol

SEED = recovery.SEED
MARKS = ("10", "30", "60")
VARIANTS = {"depth": ("full", "late"), "growth": ("matched", "extra"),
            "focus": ("focus", "uniform"), "replay": ("replay",)}


def check_protocol(actual, reference):
    # Geometry trials label the same evaluator file "checks".
    normalized = actual.copy()
    if "checks" in normalized and "evaluator" not in normalized:
        normalized["evaluator"] = normalized.pop("checks")
    if normalized != reference:
        raise ValueError("Different puzzle source, evaluator or runtime")


def receipts(folder, *, geometry=False):
    """Index the two formats by the checksum published in each study."""
    out = {}
    for path in folder.glob("puzzles/*/cases.json" if geometry else "*/puzzles.json"):
        entry = read(path)
        row = entry["record"]
        if (stamp(row) != entry["sha256"] or stamp(row["identity"]) != path.parent.name
                or row.get("panel", "puzzles") != "puzzles" or set(row["cases"]) != {"puzzles"}):
            raise ValueError(f"Changed puzzle record in {path}")
        key = digest(path) if geometry else entry["sha256"]
        out[key] = row
    return out


def flags(index, protocol, fit):
    row = index.get(fit["checks"]["puzzles"])
    if (not row or row["identity"]["weights"] != fit["weights"]
            or row["identity"]["protocol"] != stamp(protocol)):
        raise ValueError("Missing or mismatched puzzle receipt")
    x = recovery.binary(row["cases"]["puzzles"], COUNTS["puzzles"])
    summary = fit.get("panels", fit.get("stats"))
    if summary and summary["puzzles"]["count"] != int(x.sum()):
        raise ValueError("Different number of solutions")
    return x


def compare(before, after, teacher, pawn):
    if (before.shape != after.shape or before.shape != teacher.shape or before.shape != pawn.shape
            or any(x.dtype != bool or x.ndim != 1 for x in (before, after, teacher, pawn))):
        raise ValueError("Expected paired binary outcomes")
    masks = dict(all=np.ones_like(teacher), solved=teacher, missed=~teacher, both_missed=~teacher & ~pawn)
    if not all(m.any() for m in masks.values()):
        raise ValueError("Empty puzzle group")
    return {k: recovery.difference(before[m], after[m]) for k, m in masks.items()}


def run(work):
    root = work/"v64"
    cache = root/"scale-eval"
    standard = receipts(cache/"panels")
    rival = receipts(cache/"rival-panels")
    protocol = cpu_protocol()
    sources, players, outcomes = {}, {}, {}

    def study(tag):
        path = RESULTS/f"v64-{tag}.json"
        raw = read(path)
        data = raw["trials"]["longer"] if tag == "attention" else raw
        if raw["role"] != "development" or data["seed"] != SEED:
            raise ValueError("Different seed or role")
        check_protocol(data["protocol"], protocol)
        sources[tag] = digest(path)
        return data

    def register(name, data, key, index=standard):
        fit = data["fits"][key]
        x = flags(index, data["protocol"], fit)
        if name in players and (players[name]["weights"] != fit["weights"]
                                or not np.array_equal(outcomes[name], x)):
            raise ValueError(f"Different answers for {name}")
        players[name] = dict(weights=fit["weights"], solved=int(x.sum()))
        outcomes[name] = x

    original = study("recovery")
    for m in MARKS:
        register("book"+m, original, m)
    for k in ("l1", "pawn"):
        register(k, original, k, rival)
    teacher, pawn = outcomes["l1"], outcomes["pawn"]
    if (teacher.sum(), pawn.sum(), (~teacher & ~pawn).sum()) != (8085, 7459, 1561):
        raise ValueError("Changed rival answers")
    pairs = {}
    for tag, arms in VARIANTS.items():
        data = study(tag)
        control = "book30" if tag == "replay" else "book10"
        register(control, data, "control")
        for arm in arms:
            register(arm, data, arm)
            pairs[arm] = (control, arm)

    attention, budget = study("attention"), study("budget")
    if budget["source"] != sources["attention"]:
        raise ValueError("Different attention study")
    for data, folder, key, name in (
        (attention, root/"attention/evaluation/longer", "reference", "book10"),
        (budget, root/"budget"/str(SEED), "fresh", "book12"),
    ):
        geometry = receipts(folder/"panels", geometry=True)
        register(name, data, key, geometry)
        register("twelve", data, "twelve", geometry)
    pairs.update(twelve=("book10", "twelve"), fresh=("book10", "book12"))

    sizes = study("size")
    for m in MARKS:
        group = dict(fits=sizes["fits"][m], protocol=sizes["protocol"])
        for model in ("book", "blunder"):
            register(model+m, group, model)
        pairs["size"+m] = ("blunder"+m, "book"+m)
    if len({p["weights"] for p in players.values()}) != len(players):
        raise ValueError("Duplicate player")
    changes = {k: dict(reference=a, challenger=b, **compare(outcomes[a], outcomes[b], teacher, pawn))
               for k, (a, b) in pairs.items()}
    return dict(role="development", seed=SEED, primary=["full", "missed"], sources=sources,
                draws=recovery.DRAWS, bootstrap_seed=recovery.BOOT, players=players, changes=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work.resolve()
    out = work/f"v64/scale-eval/book-{SEED}-errors.json"
    report = run(work)
    save(out, report)
    print(out, digest(out), report["changes"]["full"]["missed"])


if __name__ == "__main__":
    main()
