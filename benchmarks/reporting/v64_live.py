"""Read-only summary of the local Book schedules for the SSD dashboard."""

import hashlib
import json
import math
from statistics import median
from time import time


def _load(path):
    return json.loads(path.read_text())


def _score(data):
    w, d, l = (data[k] for k in ("wins", "draws", "losses"))
    n = data["attempted"]
    if n != 192 or min(w, d, l, data["incomplete"]) < 0 or w+d+l != data["completed"] or (
            w+d+l+data["incomplete"] != n):
        raise ValueError("Invalid development match results")
    return [(w + d*.5)/n, (w + d*.5 + data["incomplete"])/n]


def _bounds(values):
    if len(values) != 2 or not 0 <= values[0] <= values[1] <= 1:
        raise ValueError("Invalid probability bounds")
    return values


def _match(data):
    groups = data["grouped"]
    observed = _score(data)
    if groups["families"] != 50 or observed != data["observed_score_bounds"]:
        raise ValueError("Mismatch between match scores and receipts")
    return dict(bounds=observed, family_interval=_bounds(groups["paired_bootstrap_95pct"]))


def _result(file, budget, seed, weights):
    study = _load(file)
    fit = study["fits"][str(budget)]
    games = study["games"]
    if (study["role"] != "development" or study["seed"] != seed or study["millions"] != budget
            or fit["weights"] != weights or fit["seed"] != seed or fit["millions"] != budget
            or games["starts"] != 96 or games["families"] != 50
            or not math.isfinite(fit["kl"]) or fit["kl"] < 0):
        raise ValueError("Measurements belong to a different fit or panel")
    scores = games["scores"][str(budget)]
    return dict(kl=fit["kl"], **{name: _score(scores[name]) for name in ("l1", "pawn")},
                intervals={k: _match(scores[k])["family_interval"] for k in ("l1", "pawn")
                           if "grouped" in scores[k]})


def _sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def _game_predictions(file, report, seed):
    if not file.is_file():
        return None
    study = _load(file)
    games = study["games"]
    if (not report.is_file() or study["early"] != _sha(report) or study["seed"] != seed
            or study["role"] != "development" or study["budgets"] != [10, 30, 60]
            or games["starts"] != 96 or games["families"] != 50 or games["attempted"] != 1536):
        raise ValueError("Different early match study")
    results = {}
    for rival in ("pawn", "l1"):
        scores = {str(m): _match(games["scores"][str(m)][rival]) for m in (2, 4, 8)}
        curves = study["forecasts"][rival]
        if not {"flat", "log_positions"} <= set(curves) <= {"flat", "log_positions", "zero", "free"}:
            raise ValueError("Unknown match forecast")
        fits = {}
        for method, future in curves.items():
            fits[method] = {str(m): {k: _bounds(future[str(m)][k]) for k in ("bounds", "family_interval")}
                            for m in study["budgets"]}
        results[rival] = dict(scores=scores, forecasts=fits)
    return results


def _diagnostics(work, seed):
    """Show saved starts, fully trained schedules and published projections separately."""
    root = work/"v64"
    report = root/"scale-eval"/f"book-{seed}-early.json"
    data = _load(report) if report.is_file() else None
    if data and (data["seed"] != seed or data["role"] != "development"
                 or data["panel"]["boards"] != 8192 or data["panel"]["panel"] != "v59"):
        raise ValueError("Different diagnostic study")
    points = []
    for m in (2, 4, 8):
        folder = root/"forks"/f"book-{seed}-{m}m"
        row = dict(millions=m, stage="planned", visits=0, kl=None)
        points.append(row)
        saved = folder/"donor.json"
        if saved.is_file():
            donor = _load(saved)
            progress = donor["progress"]
            if (donor["millions"] != m or donor["donor"] != 10 or progress["spec"]["seed"] != seed
                    or progress["curve"][-1]["positions"] != m*750_000):
                raise ValueError("Invalid split for early diagnostics")
            row["stage"] = "saved"
        cursor = folder/"cooldown/progress.json"
        if cursor.is_file():
            progress = _load(cursor)
            visited = progress["curve"][-1]["positions"]-m*750_000
            if (row["stage"] != "saved" or progress["spec"]["positions"] != m*1_000_000
                    or progress["spec"]["seed"] != seed or not 0 <= visited <= m*250_000):
                raise ValueError("Invalid diagnostic cursor")
            row.update(stage="checkpoint", visits=visited)
        done = folder/"finished.json"
        if done.is_file():
            finish = _load(done)
            if (row["visits"] != m*250_000 or finish["new_visits"] != row["visits"]
                    or finish["model"] != _sha(folder/"cooldown/model.json")):
                raise ValueError("Invalid early diagnostic completion")
            row.update(stage="finished")
        if data:
            fit = data["observed"][str(m)]
            if (row["stage"] != "finished" or fit["completion"] != _sha(done)
                    or fit["seed"] != seed or fit["millions"] != m
                    or not math.isfinite(fit["kl"]) or fit["kl"] < 0):
                raise ValueError("Diagnostic result belongs to a different model")
            row["kl"] = fit["kl"]
    forecasts = {}
    if data:
        for name in ("zero", "free", "v63_0.5"):
            if name == "v63_0.5":
                predicted = data["previous"][name]
            elif data["early"][name] is None:
                continue
            else:
                predicted = data["early"][name]["forecast"]
            selected = {str(m): predicted[str(m)] for m in (10, 30, 60, 180)}
            if not all(math.isfinite(x) and x > 0 for x in selected.values()):
                raise ValueError("Invalid forecast")
            forecasts[name] = selected
    matches = _game_predictions(report.with_name(f"book-{seed}-early-games.json"), report, seed)
    return dict(points=points, forecasts=forecasts, matches=matches)


def snapshot(work, seed=6411, *, now=None):
    """Expose numbers and phase labels only. Uncommitted batches expire on a stalled run."""
    now = time() if now is None else now
    root = work / "v64/scale"
    budgets = []
    for m in (10, 30, 60):
        name = f"book-{seed}-{m}m"
        dest = root/name
        target = m*1_000_000
        info = dict(target=target, stage="queued", saved=0, rows=0, inherited=0,
                    running=False, rate=None, result=None, points=[])
        budgets.append(info)
        if not dest.exists():
            continue
        history = dest/"progress.json"
        if history.is_file():
            record = _load(history)
            spec, curve = record["spec"], record["curve"]
            if (spec["seed"] != seed or spec["positions"] != target or spec["size"] != "book"
                    or spec["params"] != 982214 or spec["passes"] != 2
                    or len(curve)*500_000 != curve[-1]["positions"] or curve[-1]["positions"] > target):
                raise ValueError("Unexpected training checkpoint")
            start = spec.get("share_from", {}).get("positions", 0)
            elapsed = [r["train_s"] for r in curve[start//500_000:][-5:]]
            info.update(saved=curve[-1]["positions"], rows=curve[-1]["positions"],
                        stage="checkpoint", inherited=start)
            for row in curve:
                if "dev" in row:
                    dev = row["dev"]
                    if (not 0 <= dev["hits"] <= 8192 or not 0 <= dev["unscored"] <= 8192-dev["hits"]
                            or not math.isfinite(dev["ce"]) or dev["ce"] < 0):
                        raise ValueError("Invalid archive metrics")
                    info["points"].append(dict(positions=row["positions"], hits=dev["hits"],
                                               ce=dev["ce"], unscored=dev["unscored"]))
            if elapsed and min(elapsed) > 0:
                info["rate"] = 500_000 / median(elapsed)
        if (dest/"completed.json").is_file():
            done = _load(dest/"completed.json")
            model = dest/"model.json"
            if (info["saved"] != target or done["new_visits"] != target-info["inherited"]
                    or done["model"] != _sha(model)):
                raise ValueError("Wrong completion receipt")
            info.update(stage="finished")
            file = work/"v64/scale-eval"/(name+".json")
            if file.is_file():
                info["result"] = _result(file, m, seed, _load(model)["weights_sha256"])
            continue
        if not (dest/"live.json").exists():
            continue
        ping = _load(dest/"live.json")
        if ping["goal"] != target or ping["seed"] != seed:
            raise ValueError("Mismatched live run")
        if (dest/"STOP").exists() or (root.parent/"STOP").exists():
            info.update(stage="paused", paused_phase=ping["phase"])
        elif ping["phase"] == "prepared":
            info.update(stage="prepared")
        elif 0 <= now - ping["updated"] < 60 and ping["phase"] in ("training", "labeling", "audit"):
            info.update(stage=ping["phase"], running=True)
            if info["stage"] == "training":
                rows = ping.get("positions", 0)
                if not 0 <= rows <= target:
                    raise ValueError("Invalid live cursor")
                info["rows"] = max(rows, info["saved"])
                if info["rate"] is None and ping.get("rate", 0) > 0:
                    info["rate"] = ping["rate"]
        elif ping["phase"] == "labeling":
            info.update(stage="paused", paused_phase="labeling")
    return dict(seed=seed, runs=budgets, diagnostics=_diagnostics(work, seed))
