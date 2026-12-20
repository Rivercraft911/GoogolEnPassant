"""Audit predeclared scaling forecasts against the finished Book development games."""

import argparse
import math
from pathlib import Path

from benchmarks.evaluation import v64_endpoints as score
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_early as early, v64_endpoints as study
from benchmarks.reporting.v64_live import _score
from benchmarks.reporting.v64_panels import COUNTS
from benchmarks.training.v64_scale import stages


BUDGETS = (10, 30, 60)


def forecast_errors(observed, predictions):
    """Report each prospective error in nats without fitting a new curve to the answers."""
    if not observed or not predictions:
        raise ValueError("Missing observations or forecasts")
    errors = {}
    for name, estimates in predictions.items():
        cases = {}
        for mark, actual in observed.items():
            expected = estimates[str(mark)]
            if not all(0 < x < math.inf for x in (expected, actual)):
                raise ValueError("Invalid policy error")
            cases[str(mark)] = dict(predicted=expected, observed=actual,
                                    observed_minus_predicted=actual-expected, absolute=abs(actual-expected))
        errors[name] = dict(errors=cases, mean_absolute=sum(v["absolute"] for v in cases.values())/len(cases),
                            at_180m=estimates["180"])
    return errors


def score_errors(matches, forecasts):
    """Bound absolute score errors in percentage points without imputing unfinished games."""
    if not matches or set(forecasts) != set(study.RIVALS):
        raise ValueError("Missing rivals or measured scores")
    result = {}
    for rival, strategies in forecasts.items():
        if not {"flat", "log_positions"} <= set(strategies) <= {"flat", "log_positions", "zero", "free"}:
            raise ValueError("Missing baseline or unexpected score prediction")
        result[rival] = {}
        for name, projections in strategies.items():
            errors = {}
            for mark, rows in matches.items():
                a, b = rows[rival]["observed_score_bounds"]
                p, q = projections[mark]["bounds"]
                if not (0 <= a <= b <= 1 and 0 <= p <= q <= 1):
                    raise ValueError("Expected observed and forecast score bounds")
                low = 100*max(0., a-q, p-b)
                high = 100*max(abs(a-q), abs(b-p))
                errors[mark] = dict(observed=[a, b], predicted=[p, q], absolute_pp=[low, high])
            result[rival][name] = dict(errors=errors, mean_absolute_pp=[
                sum(v["absolute_pp"][i] for v in errors.values())/len(errors) for i in range(2)])
    return result


def scaling(losses):
    """Local slope between successive finished budgets. These share one seed."""
    marks = sorted(losses)
    result = {}
    for a, b in zip(marks, marks[1:]):
        if not 0 < a < b or not all(0 < losses[m] < math.inf for m in (a, b)):
            raise ValueError("Expected positive data sizes and losses")
        ratio = losses[b]/losses[a]
        power = -math.log(ratio)/math.log(b/a)
        result[f"{a}m-{b}m"] = dict(kl_drop=losses[a]-losses[b], relative_drop=1-ratio,
                                     effective_exponent=power, implied_drop_per_doubling=1-2**-power)
    return result


def budget_costs(fits, forks, cache):
    """Exclude repeated histories from billed visits. Charge each input only once."""
    bill, cursor = {}, 0
    for mark in sorted(fits):
        row = fits[mark].row
        inherited = row.get("share_from", {}).get("positions", 0)
        if inherited != 3*cursor//4:
            raise ValueError("Inconsistent amount of inherited training")
        visits = row["positions"]-inherited
        seconds = sum(r["train_s"] for r in row["curve"] if r["positions"] > inherited)
        if len(row["curve"]) != 2*mark or not 0 < seconds < math.inf:
            raise ValueError("Missing training records")
        bill[str(mark)] = dict(visits=visits, train_s=seconds, inherited=inherited, rate=visits/seconds)
        cursor = row["positions"]
    extra = {}
    for m, model in forks.items():
        tail = model.row["curve"][3*m//2:]
        if len(tail)*500_000 != m*250_000:
            raise ValueError("Diagnostic repeats the shared prefix")
        extra[str(m)] = dict(visits=m*250_000, train_s=sum(row["train_s"] for row in tail))
    rows = cache["shards"]
    if (sum(block["rows"] for block in rows) != cursor or any(not 0 < block["seconds"] < math.inf
            or not block["seconds"] <= block["preparation_s"] < math.inf for block in rows)):
        raise ValueError("Incomplete or invalid teacher time")
    parts = list(bill.values()) + list(extra.values())
    actual = sum(v["visits"] for v in parts)
    independent = (sum(fits)+sum(forks))*1_000_000
    return dict(main=bill, diagnostics=extra, visits=actual, independent_visits=independent,
                saved_visits=independent-actual, visit_multiplier=independent/actual,
                training_s=sum(v["train_s"] for v in parts), labeled=cursor,
                teacher_s=sum(block["seconds"] for block in rows),
                preparation_including_teacher_s=sum(block["preparation_s"] for block in rows))


def check_match(row):
    low, high = _score(row)
    if (row["observed_score_bounds"] != [low, high]
            or row["score"] != (low if low == high else None)
            or row["grouped"]["families"] != 50
            or len(row["grouped"]["paired_bootstrap_95pct"]) != 2):
        raise ValueError("Changed paired score or family grouping")


def verify_games(games, marks):
    """Each new comparison includes previous rival games. Direct games use only the latest player."""
    latest = max(marks)
    expected = {f"{latest}m-{k}m" for k in marks if k < latest}
    if (games["starts"] != 96 or games["families"] != 50 or games["group_plies"] != 4
            or set(games["scores"]) != set(map(str, marks)) or set(games["direct"]) != expected
            or set(games["changes"]) != expected or games["cap"] != score.CAP):
        raise ValueError("Different league or matchup list")
    for rows in games["scores"].values():
        if set(rows) != set(study.RIVALS):
            raise ValueError("Missing fixed rival")
        for row in rows.values():
            check_match(row)
    for row in games["direct"].values():
        check_match(row)
    all_games = [r for rows in games["scores"].values() for r in rows.values()] + list(games["direct"].values())
    if any(sum(r[key] for r in all_games) != games[key] for key in ("attempted", "completed", "incomplete")):
        raise ValueError("Mismatched match totals")


def compare_early(work, root, seed, players, initial, current):
    """Pair the saved rival games at each long budget with those of the three short fits."""
    from benchmarks.data.rev2_cache import check
    from benchmarks.evaluation.rev2_league import RIVALS, opening_book
    from benchmarks.reporting.rev2_endpoint_games import paired_change
    from benchmarks.training.rev2_study import opening_scores

    starts, sha, families = opening_book(work, "final")
    if initial["openings"] != sha:
        raise ValueError("Changed opening file")
    check(starts, sha)
    groups = {}
    for mark, rivals in {**initial["scores"], **current}.items():
        for k, row in rivals.items():
            score.guard(work)
            path = root/"matches"/str(seed)/f"{mark}m-vs-{k}"
            saved = read(check(path/"summary.json", row["receipt"]))
            if (saved["openings_sha256"] != sha or saved["opponent"]["weights_sha256"] != RIVALS[k][1]
                    or saved["candidate"]["weights_sha256"] != players[int(mark)].row["weights_sha256"]
                    or saved["observed_score_bounds"] != row["observed_score_bounds"]):
                raise ValueError("Changed early comparison")
            groups[mark, k] = opening_scores([path], {"by_run": [saved]})
    return {f"{mark}m-{base}m": {
        k: paired_change(groups[mark, k], groups[base, k], families) for k in study.RIVALS}
        for mark in current for base in initial["scores"]}


def run(work, seed, through):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    score.guard(work)
    marks = BUDGETS[:BUDGETS.index(through)+1]
    root = work/"v64/scale-eval"
    receipts = {}

    def load(key):
        path = root/f"book-{seed}-{key}.json"
        receipts[key] = digest(path)
        return read(path)

    fits = {m: score.finished(work, stages(work/"v64/scale", seed, m)[0]) for m in marks}
    for i, m in enumerate(marks):
        score.cohort(fits[m], [fits[k] for k in marks[:i]])
    forks = {m: early.endpoint(work, seed, m, fits[10]) for m in early.EARLY}
    frozen = load("early")
    if (frozen["role"] != "development" or frozen["seed"] != seed
            or frozen["previous"] != early.frozen(study.baseline())
            or frozen["panel"]["boards"] != early.BOARDS or frozen["panel"]["panel"] != "v59"
            or any(not p.identity().items() <= frozen["observed"][str(m)].items() for m, p in forks.items())):
        raise ValueError("Mismatched early forecasts")
    losses = {m: frozen["observed"][str(m)]["kl"] for m in early.EARLY}
    if frozen["early"] != early.curves(list(losses.values())):
        raise ValueError("Changed early estimates")
    game_fits = load("early-games")
    if (game_fits["role"] != "development" or game_fits["seed"] != seed
            or game_fits["early"] != receipts["early"] or game_fits["loss"] != list(losses.values())
            or game_fits["budgets"] != list(BUDGETS) or game_fits["rivals"] != list(study.RIVALS)):
        raise ValueError("Mismatched game predictions")
    verify_games(game_fits["games"], early.EARLY)
    predictions = {**frozen["previous"], **{k: v["forecast"] for k, v in frozen["early"].items() if v}}
    matches, direct, changes, checks, panel_changes = {}, {}, {}, {}, {}
    reports = {}
    reference_protocol = None
    openings = game_fits["games"]["openings"]
    for i, m in enumerate(marks):
        score.guard(work)
        data = load(f"{m}m")
        panel = load(f"{m}m-panels")
        games = data["games"]
        if (any(doc["seed"] != seed or doc["role"] != "development" or doc["millions"] != m
                for doc in (data, panel)) or data["panel"] != frozen["panel"]
                or data["selection"] != score.SELECTION or data["laws_sha256"] != study.LAWS
                or openings != games["openings"]
                or (reference_protocol is not None and reference_protocol != panel["protocol"])):
            raise ValueError("Wrong player, panel or selection")
        openings = games["openings"]
        reference_protocol = panel["protocol"]
        verify_games(games, marks[:i+1])
        for k in marks[:i+1]:
            name = str(k)
            identity = fits[k].identity()
            result, measured = data["fits"][name], panel["stats"][name]
            if (not identity.items() <= result.items() or not identity.items() <= panel["fits"][name].items()
                    or any(measured[key]["n"] != count for key, count in COUNTS.items())
                    or result["comparison"] != study.forecasts(study.baseline(), k, result, games["scores"][name])):
                raise ValueError("Unmatched checkpoint, score or forecasts")
            if k < m and (matches[name] != games["scores"][name] or reports[name] != result
                          or checks[name] != measured):
                raise ValueError("Previous measurements changed")
            reports[name], checks[name], matches[name] = result, measured, games["scores"][name]
            losses[k] = result["kl"]
        if set(games["changes"]) != set(panel["comparisons"]):
            raise ValueError("Matches and panels have different pairs")
        direct.update(games["direct"])
        changes.update(games["changes"])
        panel_changes.update(panel["comparisons"])
    manifest = work/"v63/scale-cache"/f"manifest{2*through}.json"
    if digest(manifest) != fits[through].sources["manifest"]:
        raise ValueError("Changed cache")
    rows = [row for m in matches.values() for row in m.values()] + list(direct.values())
    counts = {key: sum(row[key] for row in rows) for key in ("attempted", "completed", "incomplete")}
    from_early = compare_early(work, root, seed, {**fits, **forks}, game_fits["games"], matches)
    return dict(role="development", seed=seed, millions=through, params=982_214, receipts=receipts,
                frozen=frozen, forecasts=forecast_errors({m: losses[m] for m in marks}, predictions),
                early_games=game_fits, score_forecasts=score_errors(matches, game_fits["forecasts"]),
                change_from_early=from_early,
                local_slopes=scaling(losses), costs=budget_costs(fits, forks, read(manifest)),
                fits=reports, stats=checks, panel_changes=panel_changes,
                games=dict(openings=openings, scores=matches, direct=direct, changes=changes, **counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=6411)
    parser.add_argument("--through", required=True, type=int, choices=BUDGETS)
    args = parser.parse_args()
    work = args.work.resolve()
    result = run(work, args.seed, args.through)
    out = work/"v64/scale-eval"/f"book-{args.seed}-laws-{args.through}m.json"
    save(out, result)
    print(out, digest(out), result["games"]["attempted"], "distinct games")


if __name__ == "__main__":
    main()
