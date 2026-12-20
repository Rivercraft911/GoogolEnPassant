"""Validate finished Book fits and evaluate the V63 development panels on CPU."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import BLOCK, PROTECTED, check
from benchmarks.evaluation import rev2_matches as matches
from benchmarks.evaluation.rev2_matches import L1, digest, read


SELECTION = "ee67b8376b95027c3fa1f6abdd7311309d9fce4efefe1fc458feac7d4ad519f1"
CAP = 320
RULES = "Greedy first maximum, queen promotions, immediate draw claims, no search"


@dataclass(frozen=True)
class Fit:
    weights: Path
    row: dict
    sources: dict

    @property
    def millions(self):
        return self.row["positions"] // 1_000_000

    @property
    def seed(self):
        return self.row["seed"]

    def identity(self):
        return dict(seed=self.seed, millions=self.millions, weights=self.row["weights_sha256"],
                    **self.sources)


def guard(work):
    if (work / "v64/STOP").exists() or (work / "v64/scale-eval/STOP").exists():
        raise SystemExit("Stop requested")
    from benchmarks.reporting.rev2_endpoint_games import guard as original

    original(work)


def finished(work, folder):
    """Bind the actual fit to its verified prefix without loading the training arrays."""
    from benchmarks.data.rev2_scale_cache import TRAIN_DEV
    from benchmarks.reporting.rev2_endpoints import finished as check_schedule
    from benchmarks.training.rev2 import select

    meta = folder / "model.json"
    row = read(meta)
    positions = row["positions"]
    if (type(positions) is not int or positions not in (10_000_000, 30_000_000, 60_000_000)
            or row.get("inference") != "rev2" or row.get("size") != "book"
            or type(row.get("seed")) is not int or not row.get("init")):
        raise ValueError("Expected a finished 10M, 30M or 60M Book")
    n = positions // BLOCK
    cache = work / "v63/scale-cache"
    verification = cache / f"verified{n}-metal.json"
    audit = read(verification)
    manifest = check(cache / f"manifest{n}.json", audit["manifest"])
    data = read(manifest)
    cache_request = read(check(cache / "request.json", data["request"]))
    base = dict(format=1, selection=SELECTION, teacher=L1, dev=TRAIN_DEV, batch=64)
    if (any(doc.get(key) != value for doc in (data, cache_request) for key, value in base.items())
            or row["dev_sha256"] != TRAIN_DEV
            or audit["device"] != "metal" or len(audit["checks"]) != n
            or len(data["shards"]) != n or len(row.get("curve", [])) != n):
        raise ValueError("Unexpected training selection, audit or incomplete schedule")
    for i, (item, test, step) in enumerate(zip(data["shards"], audit["checks"], row["curve"], strict=True)):
        if (item["file"] != f"shard{i:03d}.npz" or item["index"] != i or item["rows"] != BLOCK
                or item["request"] != data["request"] or item["teacher"] != L1
                or test["file"] != item["file"] or test["rows"] != BLOCK or test["checked"] != 256
                or test["flips"] or not 0 <= test["max_error"] <= 1e-5
                or step["positions"] != (i+1)*BLOCK or step["step"] != (i+1)*977 or not step["order"]):
            raise ValueError(f"Unexpected block, teacher check or training cursor at block {i}")
    shards, _ = select(manifest, positions)
    pin = dict(seed=row["seed"], weights=row["weights_sha256"], metadata=digest(meta))
    weights = check_schedule(folder, "book", positions // 1_000_000, pin, shards)
    sources = dict(metadata=pin["metadata"], manifest=audit["manifest"], verification=digest(verification))
    # The local runner also publishes a completion receipt. Never score an in-progress publication.
    request, completed = folder / "request.json", folder / "completed.json"
    if request.exists() or completed.exists():
        done = read(completed)
        spec = read(check(request, done["request"]))
        prev = row.get("share_from", {})
        if (done["model"] != pin["metadata"] or done["new_visits"] != positions - prev.get("positions", 0)
                or spec["selection"] != SELECTION or spec["manifest"] != sources["manifest"]
                or spec["audit"] != sources["verification"] or spec["seed"] != row["seed"]
                or spec["positions"] != positions or spec["parent"] != prev.get("model_sha256")):
            raise ValueError("Training receipts disagree with the finished model or data")
        sources["completion"] = digest(completed)
    return Fit(weights, row, sources)


def cohort(current, earlier):
    """Require a shared initialization, data prefix and per-block permutations."""
    ref = current.row
    fits = {current.millions: current}
    for fit in earlier:
        row = fit.row
        if (fit.millions >= current.millions or fit.millions in fits or fit.seed != current.seed
                or row["init"] != ref["init"] or row["shards"] != ref["shards"][:len(row["shards"])]
                or row["weights_sha256"] in {f.row["weights_sha256"] for f in fits.values()}
                or any(a["order"] != b["order"] for a, b in zip(row["curve"], ref["curve"]))):
            raise ValueError("Expected distinct, earlier budgets of the same seed and training order")
        if "share_from" in ref:
            cut = 3 * len(row["shards"]) // 4
            if ref["curve"][:cut] != row["curve"][:cut]:
                raise ValueError("Different pre-decay training history")
        fits[fit.millions] = fit
    return dict(sorted(fits.items()))


def losses(work, root, fits, stop, *, by_board=None, choices=None):
    """Recompute the V59 legal-policy KL with the original CPU batches and target."""
    from benchmarks.reporting import rev2_endpoints as original
    from benchmarks.reporting.rev2_generalization import divergence
    from benchmarks.training.rev2 import load_model
    from benchmarks.training.scale_screen import evaluate

    stop()
    data, scores, teacher = original.panel(work, None, stop, "v59", scratch=root)
    target = data[4]
    if choices is not None:
        choices.update(l1=teacher.argmax(1), archive=scores.argmax(1), blend=target.argmax(1))
    entropy = -(target * np.log(np.where(target > 0, target, 1.))).sum(1).mean()
    info = dict(panel="v59", development=PROTECTED[original.DEV], boards=len(scores),
                teacher=L1, target_entropy=float(entropy),
                target_teacher_agreement=float((target.argmax(1) == teacher.argmax(1)).mean()))
    results = {}
    for mark, fit in fits.items():
        stop()
        model = load_model(fit.weights)
        # Keep the original 128-row inference batches and check stops every 1,024 rows.
        parts = []
        for start in range(0, len(scores), 1024):
            stop()
            sl = slice(start, start + 1024)
            parts.append(evaluate(model, [v[sl] for v in data], scores[sl], 128)[1])
        loss, pred = (np.concatenate([p[k] for p in parts]) for k in ("loss", "pred"))
        kl = divergence(loss, target)
        if by_board is not None:
            by_board[mark] = kl.copy()
        if choices is not None:
            choices[str(mark)] = pred.copy()
        results[mark] = dict(ce=float(loss.mean()), kl=float(kl.mean()),
                             target_agreement=float((pred == target.argmax(1)).mean()),
                             teacher_agreement=float((pred == teacher.argmax(1)).mean()))
        print(f"{mark}M KL {results[mark]['kl']:.6f}", flush=True)
    return info, results


def play(first, second, starts, dest, stop):
    """Resume verified blocks. Check for a stop before each batch of rival moves."""
    stop()
    if (dest / "summary.json").exists():
        return
    choose, info = matches.load(second)

    def guarded(boards):
        stop()
        return choose(boards)

    matches._play(first, guarded, info, starts, dest, CAP, RULES)


def summarize(report, first, second, families):
    """Report caps separately and retain both score bounds for incomplete games."""
    row, = report["by_run"]
    opponent = second.row["weights_sha256"] if isinstance(second, Fit) else second
    n = report["games"]
    done = report["wins"] + report["draws"] + report["losses"]
    if (row["candidate"]["weights_sha256"] != first.row["weights_sha256"]
            or row["candidate"]["metadata_sha256"] != first.sources["metadata"]
            or row["candidate"]["seed"] != first.seed or row["opponent"]["weights_sha256"] != opponent
            or (isinstance(second, Fit) and row["opponent"]["metadata_sha256"] != second.sources["metadata"])
            or row["cap"] != CAP or row["rules"] != RULES or row["device"] != "cpu"
            or row["block_size"] != matches.BLOCK or n != 2*len(families)
            or done + report["incomplete"] != n or report["grouped"]["families"] != len(set(families))):
        raise ValueError("Mismatched players, match counts or protocol")
    return dict(attempted=n, completed=done, receipt=row["summary_sha256"], opponent=opponent,
                **{k: report[k] for k in ("wins", "draws", "losses", "incomplete", "score",
                                         "observed_score_bounds", "grouped")})


def verify(dest, starts, pooled, first, second, families, stop):
    """Replay every saved UCI history, then recover both colors per opening."""
    from benchmarks.training.rev2_study import opening_scores

    stop()
    report = matches.aggregate([dest], starts, pooled, group_plies=4)
    summary = summarize(report, first, second, families)
    rows = opening_scores([dest], report)
    return summary, rows
