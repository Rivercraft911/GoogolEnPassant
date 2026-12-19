"""Project a finished schedule from two earlier endpoints under explicit loss floors.

All budgets are millions of fresh positions. This calculation uses aggregate files
only. It requires neither MLX nor the training archives.
"""

import argparse
from dataclasses import dataclass
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean


RESULTS = Path(__file__).resolve().parents[1] / "results"
RIVALS = ("l1", "pawn")
FRACTIONS = (0., .5, .75)
MARKS = (30, 60, 100, 120, 180)


def logit(p):
    if not 0 < p < 1:
        raise ValueError("A finite logit requires a score strictly between zero and one")
    return math.log(p / (1 - p))


def logistic(x):
    y = math.exp(-abs(x))
    return 1 / (1 + y) if x >= 0 else y / (1 + y)


@dataclass(frozen=True)
class Curve:
    first: dict
    last: dict
    floor: float
    alpha: float

    def estimate(self, millions):
        """Interpolate log odds of points against each rival as a linear function of KL."""
        if not math.isfinite(millions) or millions <= 0:
            raise ValueError("Expected a positive finite budget")
        kl = self.floor + (self.last["kl"] - self.floor) * (millions / self.last["millions"])**-self.alpha
        return self.at_loss(kl)

    def at_loss(self, kl):
        t = (kl - self.last["kl"]) / (self.first["kl"] - self.last["kl"])
        d = {"kl": kl}
        for rival in RIVALS:
            a, b = (logit(point[rival]) for point in (self.first, self.last))
            d[rival] = logistic(b + t * (a - b))
        return d


def fit(first, last, fraction):
    """A chosen fraction of the last observed loss remains at infinite visits."""
    n0, n1 = first["millions"], last["millions"]
    y0, y1 = first["kl"], last["kl"]
    if (not all(map(math.isfinite, (n0, n1, y0, y1))) or not 0 < n0 < n1
            or not 0 < y1 < y0 or not 0 <= fraction < 1):
        raise ValueError("Require increasing budgets, falling KL and a floor fraction in [0,1)")
    floor = fraction * y1
    alpha = math.log((y0 - floor) / (y1 - floor)) / math.log(n1 / n0)
    return Curve(first, last, floor, alpha)


def scenarios(first, last, budgets):
    output = []
    for fraction in FRACTIONS:
        c = fit(first, last, fraction)
        output.append(dict(fraction=fraction, floor=c.floor, alpha=c.alpha,
                           decline_per_doubling=1 - 2**-c.alpha,
                           limit=c.at_loss(c.floor),
                           estimates={str(n): c.estimate(n) for n in budgets}))
    return output


def continued_trend(first, last, budget):
    """An alternative with constant log odds gain per doubling, independent of loss."""
    t = math.log(budget / first["millions"]) / math.log(last["millions"] / first["millions"])
    return {r: logistic(logit(first[r]) + t * (logit(last[r]) - logit(first[r]))) for r in RIVALS}


def exact_floor(a, b, c):
    """Solve for a nonnegative floor through Blunder's three means, when one exists."""
    if not 0 < c < b < a:
        raise ValueError("Expected decreasing 1M, 5M and 10M losses")
    # At fixed 1M and 10M the interpolated 5M loss falls monotonically with the
    # floor. Compute the weighted geometric mean in log space near the boundary.
    t = math.log10(5.)
    if b > math.exp((1-t)*math.log(a) + t*math.log(c)):
        return None
    lo, hi = 0., c
    for _ in range(50):
        f = (lo + hi) / 2
        mid = f + math.exp((1-t)*math.log(a-f) + t*math.log(c-f))
        if mid > b:
            lo = f
        else:
            hi = f
    return (lo + hi) / 2


def sensitivity(rows):
    """Vary the seed at every Blunder budget. These combinations are dependent."""
    losses = [[r["kl"] for r in rows[key]] for key in ("1", "5", "10")]
    cases = [exact_floor(*y) for y in product(*losses)]
    valid = [x for x in cases if x is not None]
    return dict(three_means=exact_floor(*map(mean, losses)), combinations=len(cases),
                no_solution=cases.count(None), feasible_range=[min(valid), max(valid)] if valid else None)


def observed(loss, games):
    """Require identical players, complete colors and matched opponent groups."""
    if (loss["sources"] != games["sources"] or loss["panel"] != "v59"
            or loss["boards"] != 8192 or games["role"] != "development"
            or games["starts"] != 96 or games["families"] != 50):
        raise ValueError("Different inputs or protocol")
    values = {}
    weights = set()
    for size, marks in loss["results"].items():
        points = {}
        for mark, rows in marks.items():
            by_seed = [(row["seed"], row["weights"]) for row in rows]
            if not rows or len({s for s, _ in by_seed}) != len(rows):
                raise ValueError("Missing or repeated seed")
            for row in rows:
                if row["weights"] in weights or not math.isclose(
                        row["kl"] + loss["target_entropy"], row["ce"], abs_tol=1e-10):
                    raise ValueError("Repeated fit or inconsistent KL")
                weights.add(row["weights"])
            point = dict(millions=int(mark), seeds=len(rows), kl=mean(r["kl"] for r in rows),
                         kl_range=[min(r["kl"] for r in rows), max(r["kl"] for r in rows)])
            for rival in RIVALS:
                score = games["scores"][f"{size}-vs-{rival}"][mark]
                n = score["games"]
                if ([(r["seed"], r["weights"]) for r in score["by_seed"]] != by_seed
                        or n != 2 * games["starts"] * len(rows) or score["incomplete"]
                        or score["wins"] + score["draws"] + score["losses"] != n):
                    raise ValueError("Incomplete or misaligned games")
                value = (score["wins"] + score["draws"] / 2) / n
                bounds = score["observed_score_bounds"]
                if len(bounds) != 2 or any(not math.isclose(b, value) for b in bounds):
                    raise ValueError("Inconsistent scores")
                point[rival] = value
                point[rival + "_ci"] = score["grouped"]["paired_bootstrap_95pct"]
            points[mark] = point
        values[size] = points
    return values


def study(loss, games):
    data = observed(loss, games)
    if {s: sorted(map(int, d)) for s, d in data.items()} != {"book": [1, 10], "blunder": [1, 5, 10]}:
        raise ValueError("Missing endpoint or unexpected schedule")
    fits = {s: scenarios(d["1"], d["10"], MARKS) for s, d in data.items()}
    continued = {s: {str(m): continued_trend(d["1"], d["10"], m) for m in MARKS}
                 for s, d in data.items()}
    # The five-million result is excluded from the fit used for long projections.
    # For the retrospective test, no 10M observation sets a floor or coefficient.
    b = data["blunder"]
    backtest = scenarios(b["1"], b["5"], [10])
    for row in backtest:
        prediction = row["estimates"]["10"]
        row["error"] = {k: prediction[k] - b["10"][k] for k in ("kl", *RIVALS)}
    return dict(unit="million fresh positions", observed=data, scenarios=fits,
                continued_trend=continued, blunder_10m_backtest=backtest,
                continued_trend_10m_backtest=continued_trend(b["1"], b["5"], 10),
                blunder_floor_sensitivity=sensitivity(loss["results"]["blunder"]))


def report(directory):
    paths = {s: directory / f"v63-endpoint-{s}.json" for s in ("v59", "games", "overlap")}
    raw = {k: p.read_bytes() for k, p in paths.items()}
    loss, overlap = json.loads(raw["v59"]), json.loads(raw["overlap"])
    panel = overlap["panels"][loss["panel"]]
    selection = hashlib.sha256((directory / "v63-scale-pool.json").read_bytes()).hexdigest()
    if (overlap["development"] != loss["development"] or overlap["selection"] != selection
            or overlap["placements"] != 180_000_000 or panel["boards"] != loss["boards"]
            or panel["first"] is not None or panel["by_million"]["180"] != 0):
        raise ValueError("The loss panel must clear the proposed training selection")
    return dict(sources={k: hashlib.sha256(v).hexdigest() for k, v in raw.items()},
                panel=loss["panel"], boards=loss["boards"], target_entropy=loss["target_entropy"],
                **study(loss, json.loads(raw["games"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    print(json.dumps(report(args.results), indent=2, allow_nan=False))
