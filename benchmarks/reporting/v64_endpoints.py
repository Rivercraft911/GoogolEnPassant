"""Compare finished 10M, 30M and 60M Book schedules to the frozen V63 forecasts."""

import argparse
from functools import partial
import math
import os
from pathlib import Path

if __name__ == "__main__":
    for variable in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_endpoints as evaluation
from benchmarks.evaluation.rev2_matches import DRAWS, SEED, read, save
from benchmarks.reporting.rev2_laws import RESULTS, RIVALS


LAWS = "f78a91e7e0a96b743d44ae4e6cf6bbd2eb556715ee892403c4bdb087394394ec"


def baseline():
    """Keep the estimates frozen before seeing any revised fit."""
    return read(check(RESULTS / "v63-laws.json", LAWS))


def forecasts(laws, mark, loss, scores):
    """Absolute error in nats or percentage points. Bound unresolved scores."""
    if mark == 10:
        estimates = {"observed_v63": laws["observed"]["book"]["10"]}
    else:
        estimates = {f"floor_{r['fraction']:g}": r["estimates"][str(mark)]
                     for r in laws["scenarios"]["book"]}
        estimates["continued_trend"] = laws["continued_trend"]["book"][str(mark)]
    result = {}
    for name, estimate in estimates.items():
        row = {}
        if "kl" in estimate:
            row["kl"] = dict(predicted=estimate["kl"], actual=loss["kl"],
                             absolute_error_nats=abs(loss["kl"] - estimate["kl"]))
        for rival, observed in scores.items():
            p = estimate[rival]
            low, high = observed["observed_score_bounds"]
            observed_score = observed["score"]
            row[rival] = dict(predicted=p, actual=observed_score,
                              absolute_error_pp=None if observed_score is None else 100*abs(observed_score-p),
                              absolute_error_bounds_pp=[100*max(0., low-p, p-high),
                                                        100*max(abs(low-p), abs(high-p))])
        result[name] = row
    return result


def games(work, root, fits, laws, stop):
    from benchmarks.evaluation.rev2_league import opening_book

    stop()
    starts, sha, families = opening_book(work, "final")
    original = read(check(RESULTS / "v63-endpoint-games.json", laws["sources"]["games"]))
    if (sha, len(families), len(set(families))) != (original["openings"], original["starts"], original["families"]):
        raise ValueError("Different development opening suite")
    return matchups(work, root, fits, starts, sha, families, stop)


def matchups(work, root, fits, starts, sha, families, stop):
    """Score the same players on one verified opening book in its own results directory."""
    from benchmarks.evaluation.rev2_league import RIVALS as release
    from benchmarks.reporting.rev2_endpoint_games import paired_change

    check(starts, sha)
    current = fits[max(fits)]
    matches = root / "matches" / str(current.seed)
    scores, direct, changes, arrays = {}, {}, {}, {}

    def match(fit, name, second, expected):
        key = f"{fit.millions}m-vs-{name}"
        print(key, flush=True)
        dest = matches / key
        evaluation.play(fit.weights, second, starts, dest, stop)
        summary, rows = evaluation.verify(dest, check(starts, sha), dest / "pooled", fit, expected,
                                          families, stop)
        print(key, summary["observed_score_bounds"], summary["completed"], "completed of",
              summary["attempted"], flush=True)
        return summary, rows

    for mark, fit in fits.items():
        scores[str(mark)] = {}
        for rival in RIVALS:
            path, stamp = release[rival]
            scores[str(mark)][rival], arrays[mark, rival] = match(fit, rival, check(work / path, stamp), stamp)
    for mark, previous in fits.items():
        if previous is current:
            continue
        key = f"{current.millions}m-{mark}m"
        direct[key], _ = match(current, f"book-{mark}m", previous.weights, previous)
        changes[key] = {r: paired_change(arrays[current.millions, r], arrays[mark, r], families) for r in RIVALS}
    all_matches = [r for group in scores.values() for r in group.values()] + list(direct.values())
    totals = {k: sum(r[k] for r in all_matches) for k in ("attempted", "completed", "incomplete")}
    return dict(openings=sha, starts=len(families), families=len(set(families)), group_plies=4,
                cap=evaluation.CAP, bootstrap_seed=SEED, bootstrap_replicates=DRAWS,
                scores=scores, direct=direct, changes=changes, **totals)


def run(work, fit, previous, *, loss_only=False):
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    stop = partial(evaluation.guard, work)
    stop()
    laws = baseline()
    current = evaluation.finished(work, fit)
    fits = evaluation.cohort(current, [evaluation.finished(work, p) for p in previous])
    root = work / "v64/scale-eval"
    root.mkdir(parents=True, exist_ok=True)
    panel, losses = evaluation.losses(work, root, fits, stop)
    if (panel["panel"] != laws["panel"] or panel["boards"] != laws["boards"]
            or not math.isclose(panel["target_entropy"], laws["target_entropy"], rel_tol=0, abs_tol=2e-6)):
        raise ValueError("V59 target differs from the scaling study")
    matches = None if loss_only else games(work, root, fits, laws, stop)
    points = {}
    for mark, player in fits.items():
        scores = {} if loss_only else matches["scores"][str(mark)]
        points[str(mark)] = dict(**player.identity(), **losses[mark],
                                 comparison=forecasts(laws, mark, losses[mark], scores))
    stop()
    return dict(role="development", device="cpu", mlx=mx.__version__, seed=current.seed,
                millions=current.millions, selection=evaluation.SELECTION, laws_sha256=LAWS,
                panel=panel, fits=points, games=matches)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--previous", type=Path, action="append", default=[],
                        help="Earlier finished schedule with the same seed. Repeat for multiple comparisons.")
    parser.add_argument("--out", type=Path, required=True, help="JSON report under WORK/v64/scale-eval")
    parser.add_argument("--loss-only", action="store_true", help="Skip every game and opening")
    args = parser.parse_args(argv)
    work, out = args.work.resolve(), args.out.resolve()
    if out.suffix != ".json" or not out.is_relative_to(work / "v64/scale-eval"):
        parser.error("Choose a .json output under WORK/v64/scale-eval")
    result = run(work, args.fit.resolve(), [p.resolve() for p in args.previous], loss_only=args.loss_only)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, result)
    print(out, flush=True)


if __name__ == "__main__":
    main()
