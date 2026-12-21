"""Grade 180M Book on the original development cases and frozen 60M forecasts."""

import math

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as cases, v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import read
from benchmarks.reporting import v64_errors, v64_panels, v64_recovery, v64_refit
from benchmarks.reporting import v65_games as games
from benchmarks.reporting.rev2_comparison import paired
from gep.evaluation.puzzles import read_puzzles


def recovery(before, after, teacher, pawn, puzzles):
    """Use the full solver line. Separate cases the teacher solves from cases it misses."""
    n = v64_panels.COUNTS["puzzles"]
    flags = [v64_recovery.binary(row, n) for row in (before, after, teacher, pawn)]
    a, b, l1, rival = flags
    plies = np.array([len(row["Moves"].split()) for row in puzzles])
    if ((l1.sum(), rival.sum(), (~l1 & ~rival).sum()) != (8085, 7459, 1561)
            or len(plies) != n or (plies <= 0).any() or (plies % 2).any()):
        raise ValueError("Different reference answers or incomplete puzzle lines")
    results = v64_errors.compare(*flags)
    lengths = {}
    for turns in range(1, 5):
        mask = np.minimum(plies // 2, 4) == turns
        if not mask.any():
            raise ValueError("Empty solver length group")
        lengths["four_plus" if turns == 4 else str(turns)] = v64_recovery.difference(a[mask], b[mask])
    return dict(groups=results, solver_turns=lengths, draws=v64_recovery.DRAWS, seed=v64_recovery.BOOT)


def anchors(work, protocol, control):
    source = games.reference("recovery")
    v64_errors.check_protocol(protocol, source["protocol"])
    original = work / "v64/scale-eval"
    archive = read(check(original / f"book-{games.SEED}-60m-panels.json", games.laws()["receipts"]["60m-panels"]))
    if (archive["protocol"] != protocol or archive["fits"]["60"] != source["fits"]["60"]
            or not control.identity().items() <= source["fits"]["60"].items()):
        raise ValueError("Different reference player or protocol")
    index = v64_errors.receipts(original / "rival-panels")
    teacher, pawn = (v64_errors.flags(index, protocol, source["fits"][name]) for name in games.OPPONENTS)
    return archive, teacher, pawn


def evaluate(work, root, fits, stop):
    """Bind current predictions to the original target, evaluator and control cases."""
    boards = {}
    root.mkdir(parents=True, exist_ok=True)
    panel, losses = dev.losses(work, root, fits, stop, by_board=boards)
    prior = games.laws()
    if (panel != prior["frozen"]["panel"] or not losses[60].items() <= prior["fits"]["60"].items()
            or any(not all(math.isfinite(v) for v in row.values()) for row in losses.values())):
        raise ValueError("Different scaling loss or development panel")
    protocol = v64_panels.cpu_protocol()
    archive, teacher, pawn = anchors(work, protocol, fits[60])
    checks = cases.panels(work)
    by_case, records = {}, {}
    for m, player in fits.items():
        stop()
        cache = work / "v64/scale-eval/panels" if m == 60 else root / "panels"
        raw, by_case[m] = cases.score(player.weights.parent, player.row, checks, cache, protocol)
        records[str(m)] = dict(**player.identity(), checks={k: raw[k]["sha256"] for k in checks})
    stats, comparisons = v64_panels.changes(by_case, 180)
    if stats["60"] != archive["stats"]["60"] or records["60"] != archive["fits"]["60"]:
        raise ValueError("60M results changed")
    stop()
    puzzles = read_puzzles(check(work / cases.PUBLIC, cases.SOURCES[cases.PUBLIC]))
    groups = recovery(by_case[60]["puzzles"], by_case[180]["puzzles"], teacher, pawn, puzzles)
    return dict(panel=panel, protocol=protocol, fits=records, stats=stats, comparisons=comparisons,
                losses={str(m): loss for m, loss in losses.items()}, kl=paired([boards[180]], [boards[60]]),
                puzzles=groups)


def forecasts(results, original):
    """Only the original 96 starts belong in the comparison with projected scores."""
    prior = games.reference("refit-60m")
    base = games.laws()["games"]
    control = prior["observed"]["60"]
    if ((original["starts"], original["families"]) != games.SIZES["original"]
            or original["openings"] != base["openings"] or base["scores"]["60"] != original["control"]
            or results["fits"]["60"]["weights"] != control["weights"]
            or results["losses"]["60"]["kl"] != control["kl"]
            or any(original["control"][k]["observed_score_bounds"] != bounds
                   for k, bounds in control["scores"].items())):
        raise ValueError("Forecasts and measured control use different openings, players or loss")
    value = results["losses"]["180"]["kl"]
    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid observed divergence")
    new = dict(weights=results["fits"]["180"]["weights"], kl=value,
               scores={k: original["scores"][k]["observed_score_bounds"] for k in games.OPPONENTS})
    observed = {**prior["observed"], "180": new}
    predicted = dict(policy={k: v["forecasts"]["180"] for k, v in prior["policy"].items()},
                     matches={k: {key: data["180"] for key, data in values.items()}
                              for k, values in prior["matches"].items()})
    return dict(source=games.SOURCES["refit-60m"], observed=new, predicted=predicted,
                errors=v64_refit.errors(prior, observed)["180"])
