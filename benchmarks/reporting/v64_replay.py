"""Compare 10M boards repeated three times with 30M distinct Book boards."""

import argparse
from pathlib import Path

import mlx.core as mx

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as matches, v64_endpoints as dev
from benchmarks.evaluation.rev2_league import RIVALS, opening_book
from benchmarks.reporting import v64_extra as extra, v64_variants as variants
from benchmarks.reporting.rev2_endpoint_games import paired_change
from benchmarks.reporting.v64_depth import player
from benchmarks.reporting.v64_endpoints import RESULTS
from benchmarks.training import v64_replay as fit


def resources(row, shards, common_rate):
    """One cache entry per distinct file. Charge input reads on every visit."""
    files = {s["sha256"]: s for s in shards}
    order = [files[s["sha256"]] for s in row["shards"]]
    unique = {s["sha256"]: s for s in order}.values()
    count = sum(s["rows"] for s in order)
    fresh = sum(s["rows"] for s in unique)
    if (count != row["positions"] or fresh != row.get("fresh_positions", count)
            or not 0 < common_rate < float("inf") or len(files) != len(shards)
            or len(order) != len(row["curve"])):
        raise ValueError("Mismatched distinct rows, visits or comparison rate")
    prep = sum(s["preparation_s"] for s in unique)
    return dict(visits=count, distinct=fresh, input_bytes=sum(s["bytes"] for s in order),
                cache_bytes=sum(s["bytes"] for s in unique), preparation_s=prep,
                train_s=sum(s["train_s"] for s in row["curve"]), common_rate=common_rate,
                normalized_s=prep+count/common_rate)


def screen(direct, comparisons):
    if direct["attempted"] != 640 or direct["grouped"]["families"] != 320:
        raise ValueError("Expected all 320 primary opening families")
    checks = {k: comparisons[k]["ci95"][0] > threshold
              for k, threshold in (("puzzles", -.01), ("wins", -.02), ("draws", -.02))}
    checks["direct"] = direct["grouped"]["paired_bootstrap_95pct"][0] > .47
    return dict(criteria=checks, eligible_for_confirmation=all(checks.values()))


def expanded(work, root, control, replay, stop):
    fits, _, excluded, initial = extra.cohort(work, 30)
    path, sha, families = opening_book(work, "extra")
    extra.verify_book(matches.book(check(path, sha)), families, initial)
    base = work/"v64/extra-eval"
    prior = check(base/f"book-{fit.SEED}-extra-30m.json", matches.digest(RESULTS/"v64-extra-30m.json"))
    source = matches.read(prior)
    if (source["games"]["openings"] != sha or fits[30].identity() != control.identity()
            or source["fits"]["30"] != control.identity() or excluded["v63/extra/book.json"] != sha):
        raise ValueError("Wrong primary openings or 30M control")

    def assess(folder, first, second, identity, play):
        stop()
        print(folder.name, flush=True)
        if play:
            dev.play(first.weights, second, path, folder, stop)
        return dev.verify(folder, check(path, sha), folder/"pooled", first, identity, families, stop)

    direct, _ = assess(root/"replay-vs-fresh", replay, control.weights, control, True)
    scores, changes = dict(control={}, replay={}), {}
    for opponent in ("l1", "pawn"):
        file, stamp = RIVALS[opponent]
        weights = check(work/file, stamp)
        earlier = base/"matches"/str(fit.SEED)/f"30m-vs-{opponent}"
        row, a = assess(earlier, control, weights, stamp, False)
        if row != source["games"]["scores"]["30"][opponent]:
            raise ValueError("Different scores on the control")
        scores["control"][opponent] = row
        scores["replay"][opponent], b = assess(root/f"replay-vs-{opponent}", replay, weights, stamp, True)
        changes[opponent] = paired_change(b, a, families)
    return dict(source=matches.digest(prior), openings=sha, families=len(families),
                bootstrap_seed=matches.SEED, bootstrap_replicates=matches.DRAWS,
                direct=direct, scores=scores, changes=changes)


def run(work):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work/"v64/replay"/str(fit.SEED)

    def stop():
        dev.guard(work)
        fit.scale.guard(work, root)

    stop()
    control, spec, study, manifest, _ = fit.inputs(work)
    if matches.read(root/"study.json") != study:
        raise ValueError("Different replay input plan")
    replay = player(root/"replay", spec, control.row["curve"], validate=fit.validate)
    if control.row["weights_sha256"] == replay.row["weights_sha256"]:
        raise ValueError("Replay is a copy of the control")
    fits = dict(control=control, replay=replay)
    shards = matches.read(manifest)["shards"]
    decay = control.row["curve"][control.row["prefix_blocks"]:]
    rate = 7_500_000/sum(r["train_s"] for r in decay)
    costs = {k: resources(f.row, shards, rate) for k, f in fits.items()}
    for key, name in (("control", "fresh"), ("replay", "replay")):
        planned = study["visits"][name]
        if (costs[key]["cache_bytes"], costs[key]["distinct"]) != (planned["bytes"], planned["fresh_rows"]):
            raise ValueError("Different data cost from planned visits")
    primary = expanded(work, root/"extra", control, replay, stop)
    comparison = variants.evaluate(work, fit.SEED, fits, stop, "visits")
    decision = screen(primary["direct"], comparison["comparisons"]["replay"])
    return dict(study=matches.digest(root/"study.json"), primary=primary, costs=costs,
                decision=decision, checkpoint=study["checkpoint"], **comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work.resolve()
    result = run(work)
    out = work/f"v64/scale-eval/book-{fit.SEED}-replay.json"
    matches.save(out, result)
    print(out, matches.digest(out), result["decision"])


if __name__ == "__main__":
    main()
