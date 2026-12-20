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
    return dict(kl=fit["kl"], **{name: _score(scores[name]) for name in ("l1", "pawn")})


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
                    or done["model"] != hashlib.sha256(model.read_bytes()).hexdigest()):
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
        if ping["phase"] == "prepared":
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
    return dict(seed=seed, runs=budgets)
