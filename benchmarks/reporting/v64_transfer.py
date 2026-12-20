"""Evaluate a half-selection by each single Blunder trajectory, excluding itself."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_priority as peer


def break_even(labels, student, retained=.5, runs=1):
    """Boards per second for scoring with BOTH snapshots, paying for each teacher label only once."""
    if not (0 < labels < np.inf and 0 < student < np.inf and 0 < retained < 1
            and type(runs) is int and runs > 0):
        raise ValueError("Invalid rates, fraction or reuses")
    return 1/((1-retained)*(1/labels+runs/student))


def transfer(selectors, seeds, lost, gained):
    if (len(seeds) != len(set(seeds)) or not selectors or lost.shape != gained.shape
            or len(seeds) != len(lost) or len(seeds) < 2):
        raise ValueError("Incorrect or repeated checkpoints")
    pairs = [(key, i) for key in selectors for i, seed in enumerate(seeds) if seed != key]
    if len(pairs) % len(selectors):
        raise ValueError("Unbalanced source usage")
    def measure(group):
        weights = np.stack([selectors[key] for key, _ in group])
        ix = [i for _, i in group]
        data, delta = peer.compare(dict(chosen=weights), lost[ix], gained[ix])
        return data["chosen"], delta
    pooled, differences = measure(pairs)
    by_source = {str(key): measure([p for p in pairs if p[0] == key])[0] for key in selectors}
    return dict(pairs=[[k, seeds[i]] for k, i in pairs], pooled=pooled, by_source=by_source), differences


def run(work):
    groups, _, _ = peer.signals(work)
    panel = read(check(peer.ROOT/"v63-size-panels.json", peer.PANELS))
    players = {n: peer.measurements(work, n, panel) for n in peer.SIZES}
    base, loss, _ = players["blunder"]
    masks = {s: peer.half(loss[1][i]-loss[5][i], groups) for i, s in enumerate(base)}
    output, diffs, metrics = {}, [], []
    for name, (seeds, losses, hits) in players.items():
        report, delta = transfer(masks, seeds, losses[5]-losses[10], hits[10]-hits[5])
        output[name] = report
        diffs.extend(delta)
        metrics.extend(report["pooled"].values())
    for metric, bounds in zip(metrics, peer.intervals(diffs), strict=True):
        metric["excess_ci95"] = bounds
    def good(row):
        return ((row["loss"]["share"] or 0) >= .65 and row["loss"]["excess_ci95"][0] > 0
                and row["hits"]["excess"] >= 0)
    speed = peer.ROOT/"v64-speed.json"
    data = read(speed)
    required = break_even(data["labels"]["reference"]["rate"], data["updates"]["reference"]["rate"])
    return dict(role="development", code=digest(Path(__file__)), measured=peer.PANELS,
                speed=digest(speed), break_even_boards_per_second=required,
                panel=peer.SOURCES[peer.DEV], boards=peer.BOARDS, params=peer.SIZES,
                bootstrap=dict(seed=peer.SEED, draws=peer.DRAWS), results=output,
                eligible=all(good(v["pooled"]) for v in output.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    if (work/"v64/STOP").exists() or (work/"v64/priority/STOP").exists():
        raise SystemExit("Stop requested")
    data = run(work)
    out = work/"v64/priority/transfer.json"
    save(out, data)
    print(out, digest(out), data["eligible"], data["break_even_boards_per_second"])
    for name, vals in data["results"].items():
        print(name, vals["pooled"])


if __name__ == "__main__":
    main()
