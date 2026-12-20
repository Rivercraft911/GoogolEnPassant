"""Check whether switching to three passes during decay transfers from 10M to 60M."""
import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as arena, v64_endpoints as dev
from benchmarks.evaluation.rev2_league import RIVALS, opening_book
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_depth as depth, v64_errors as lines, v64_extra as extra
from benchmarks.reporting import v64_pass_games as previous, v64_variants as variants
from benchmarks.reporting.rev2_endpoint_games import paired_change
from benchmarks.reporting.v64_endpoints import RESULTS
from benchmarks.training import v64_late as fit

SEED = fit.SEED
RIVALS_USED = ("l1", "pawn")


def effects(rows, families):
    """The gain is late minus two passes, retaining both endpoints for unfinished games."""
    expected = {"direct"} | {k+"-"+r for k in ("control", "late") for r in RIVALS_USED}
    if (set(rows) != expected or len(families) != 320 or len(set(families)) != 320
            or any(a.shape != (1, 320, 2) or not np.isfinite(a).all() or (a < 0).any() or (a > 1).any()
                   or (a[..., 0] > a[..., 1]).any() for a in rows.values())):
        raise ValueError("Missing, nonfinite or misaligned scores")
    values, changes = dict(direct=rows["direct"]), {}
    for k in RIVALS_USED:
        a, b = rows["late-"+k], rows["control-"+k]
        values[k] = a - b[..., ::-1]
        changes[k] = paired_change(a, b, families)
    return values, changes


def matches(work, root, players, earlier, stop):
    path, sha, families = opening_book(work, "extra")
    main, _, excluded, initial = extra.cohort(work, 60)
    extra.verify_book(arena.book(check(path, sha)), families, initial)
    old = work/"v64/extra-eval"
    source = read(check(old/f"book-{SEED}-extra-60m.json", digest(RESULTS/"v64-extra-60m.json")))
    if (sha != excluded["v63/extra/book.json"] or earlier["openings"] != sha
            or source["games"]["openings"] != sha or earlier["sources"]["study"] != digest(RESULTS/"v64-depth.json")):
        raise ValueError("Different opening or depth inputs")
    results, estimates = {}, {}
    for budget, pair in players.items():
        control, late = pair["control"], pair["late"]
        if main[budget].identity() != control.identity() or late.millions != budget:
            raise ValueError("Wrong control or budget")
        folder = work/"v64/pass-games/depth" if budget == 10 else root/"extra"
        scores, arrays = {}, {}

        def assess(name, dest, first, path_b, expected):
            stop()
            if budget == 60 and first is late:
                dev.play(first.weights, path_b, path, dest, stop)
            row, values = dev.verify(dest, check(path, sha), dest/"pooled", first, expected, families, stop)
            if budget == 10 and row != earlier["scores"]["late-control" if name == "direct" else name]:
                raise ValueError("Different 10M match result")
            scores[name], arrays[name] = row, values
            print(budget, name, row["observed_score_bounds"], flush=True)

        for k in RIVALS_USED:
            file, stamp = RIVALS[k]
            rival = check(work/file, stamp)
            assess("control-"+k, old/f"matches/{SEED}/{budget}m-vs-{k}", control, rival, stamp)
            if scores["control-"+k] != source["games"]["scores"][str(budget)][k]:
                raise ValueError("Changed control score")
            assess("late-"+k, folder/f"late-vs-{k}", late, rival, stamp)
        assess("direct", folder/"late-vs-control", late, control.weights, control)
        estimates[budget], changes = effects(arrays, families)
        if budget == 10 and changes != earlier["changes"]["late-control"]:
            raise ValueError("Different 10M effect")
        results[str(budget)] = dict(scores=scores, changes=changes)
    delta = {k: paired_change(estimates[60][k], estimates[10][k], families) for k in estimates[10]}
    return dict(openings=sha, starts=320, families=320, cap=dev.CAP, group_plies=4,
                draws=arena.DRAWS, bootstrap_seed=arena.SEED, by_budget=results, difference=delta)


def puzzles(work, outcomes):
    root = work/"v64/scale-eval"
    original = read(RESULTS/"v64-recovery.json")
    protocol = outcomes["protocol"]
    lines.check_protocol(protocol, original["protocol"])
    students, rivals = lines.receipts(root/"panels"), lines.receipts(root/"rival-panels")
    control, late = [lines.flags(students, protocol, outcomes["fits"][k]) for k in ("control", "late")]
    if not np.array_equal(control, lines.flags(students, protocol, original["fits"]["60"])):
        raise ValueError("Different ordinary 60M puzzle record")
    teacher, pawn = [lines.flags(rivals, protocol, original["fits"][k]) for k in RIVALS_USED]
    return lines.compare(control, late, teacher, pawn)


def run(work):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work/"v64/late"/str(SEED)

    def stop():
        dev.guard(work)
        fit.scale.guard(work, root)

    stop()
    control, spec, study = fit.inputs(work)
    if read(root/"study.json") != study:
        raise ValueError("Changed training recipe")
    late = depth.player(root/"late", spec, control.row["curve"])
    players = dict(control=control, late=late)
    earlier = read(check(work/"v64/pass-games/depth/summary.json", digest(RESULTS/"v64-depth-games.json")))
    small = previous.cohort(work, "depth", read(RESULTS/"v64-depth.json"))
    if earlier["fits"] != {k: v.identity() for k, v in small.items()}:
        raise ValueError("Different 10M players")
    primary = matches(work, root, {10: small, 60: players}, earlier, stop)
    original = variants.evaluate(work, SEED, players, stop, "late60")
    separate = puzzles(work, original)
    costs = {k: depth.cost(f.row) for k, f in players.items()}
    sources = {k: digest(RESULTS/f"v64-{k}.json") for k in ("depth", "depth-games", "extra-60m", "recovery")}
    stop()
    return dict(study=digest(root/"study.json"), code=digest(Path(__file__)), sources=sources,
                primary=primary, costs=costs, puzzle_groups=separate, **original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work.resolve()
    result = run(work)
    dest = work/f"v64/scale-eval/book-{SEED}-late.json"
    save(dest, result)
    print(dest, digest(dest))
