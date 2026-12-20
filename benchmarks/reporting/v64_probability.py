"""Trace where probability moves as Book learns the two sources of its policy."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import v64_quality as quality
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_endpoints as original, v64_depth
from benchmarks.reporting.rev2_generalization import divergence, normalized
from benchmarks.training import rev2, v64_focus as focus


SEED = quality.SEED
DRAWS, BOOT = 4096, 641168


def mass(p, blend, teacher):
    """On disagreements, keep both favored moves separate from all remaining moves."""
    idx = np.arange(len(p))
    b, t = p[idx, blend], p[idx, teacher]
    return dict(blend=b, l1=t, other=1-b-t, margin=b-t)


def measure(logits, targets, legal):
    if (logits.shape != legal.shape or not np.isfinite(logits).all()
            or not legal.any(1).all() or (logits[~legal] > -1e7).any()):
        raise ValueError("Invalid logits or mask")
    shifted = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    total = weights.sum(1)
    p = weights/total[:, None]
    loss = {}
    for k, q in targets.items():
        if q.shape != p.shape or np.any(q[~legal]):
            raise ValueError("Illegal target or different panel")
        ce = np.log(total) - (q*shifted).sum(1)
        loss[k] = divergence(ce, q)
    return p, loss


def summarize(values):
    return {name: float(series.mean()) for name, series in values.items()}


def intervals(values, draws=DRAWS):
    """Resample positions with identical draws for every quantity in a given contrast."""
    rng = np.random.default_rng(BOOT)
    data = np.stack(list(values.values()))
    if data.ndim != 2 or not data.shape[1] or not np.isfinite(data).all():
        raise ValueError("Expected finite paired series")
    n = data.shape[1]
    sample = np.empty((draws, len(values)))
    for i in range(0, draws, 128):
        block = sample[i:i+128]
        ids = rng.integers(n, size=(len(block), n), dtype=np.int32)
        for j, col in enumerate(data):
            block[:, j] = col[ids].mean(1)
    limits = np.quantile(sample, [.025, .975], axis=0)
    return {k: dict(mean=float(data[i].mean()), ci95=limits[:, i].tolist()) for i, k in enumerate(values)}


def gains(before, after):
    """Entropy cancels for each fixed target, leaving a linear change in cross-entropy."""
    gain = dict(blend=before["blend"]-after["blend"], l1=.8*(before["l1"]-after["l1"]),
                archive=.2*(before["archive"]-after["archive"]))
    if not np.allclose(gain["blend"], gain["l1"]+gain["archive"], atol=1e-5, rtol=0):
        raise ValueError("Target gains did not reproduce the overall KL reduction")
    return gain


def group(selected, targets, players, changes, *, distinct, draws=DRAWS):
    if not selected.any():
        raise ValueError("Empty subset")
    result = dict(boards=int(selected.sum()), students={}, changes={})
    if distinct:
        b = targets["blend"][selected].argmax(1)
        t = targets["l1"][selected].argmax(1)
        if (b == t).any():
            raise ValueError("Agreement in the disagreement group")
        reference = {k: mass(v[selected], b, t) for k, v in targets.items()}
        result["targets"] = {k: summarize(values) for k, values in reference.items()}
    values, losses = {}, {}
    for k, (p, kl) in players.items():
        losses[k] = {key: v[selected] for key, v in kl.items()}
        row = result["students"][k] = dict(kl=summarize(losses[k]))
        if distinct:
            col = values[k] = mass(p[selected], b, t)
            col["distance"] = np.abs(col["margin"] - reference["blend"]["margin"])
            row["probability"] = summarize(col)
            choice = p[selected].argmax(1)
            row["favorites"] = dict(blend=int((choice == b).sum()), l1=int((choice == t).sum()))
    for earlier, later in changes:
        delta = gains(losses[earlier], losses[later])
        if distinct:
            delta.update({"change_"+k: values[later][k]-values[earlier][k] for k in values[earlier]})
        result["changes"][f"{later}-{earlier}"] = intervals(delta, draws)
    return result


def focused(work, root, records, slots, fits):
    folder = work/"v64/focus"/str(SEED)
    path = root/f"book-{SEED}-focus.json"
    report = read(path)
    control, source, design = focus.inputs(work)
    if (control.identity() != fits["10"].identity() or report["study"] != digest(folder/"study.json")
            or design != read(folder/"study.json")):
        raise ValueError("Changed emphasis study or control")
    for arm in focus.ARMS:
        fit = v64_depth.player(folder/arm, focus.schedule(source, arm), control.row["curve"],
                               validate=focus.validate)
        expected = report["moves"]["receipts"][arm]["players"]
        plan = read(check(folder/"grades"/arm/"players.json", expected))
        if plan["player"] != fit.identity() or report["fits"][arm]["weights"] != fit.identity()["weights"]:
            raise ValueError("Mismatched policy player")
        slots[arm] = np.array(plan["slots"][arm])
        records[arm] = report["fits"][arm]
        fits[arm] = fit
    return digest(path)


def run(work, through, *, emphasis=False):
    if through not in (30, 60) or (emphasis and through != 60):
        raise ValueError("Expected 30M, 60M or the final emphasis comparison")
    root = work/"v64/scale-eval"
    stop = partial(quality.dev.guard, work)
    meta, slots, grades, _ = quality.measure(work, through, False)
    path = root/f"book-{SEED}-quality-{through}m.json"
    if not meta.items() <= read(path).items():
        raise ValueError("Grade receipts changed")
    sources = dict(quality=digest(path))
    fits = {str(m): fit for m, fit in quality.cohort(work, through).items()}
    changes = [("2", "10"), ("10", "30")]
    if through == 60:
        changes.append(("30", "60"))
    records = dict(meta["fits"])
    if emphasis:
        sources["focus"] = focused(work, root, records, slots, fits)
        changes.extend([("10", "focus"), ("10", "uniform"), ("uniform", "focus")])
    data, _, teacher = original.panel(work, None, stop, "v59", scratch=root)
    archive = rev2.load_inputs(work/original.DEV, 8192, 0.)
    if any(not np.array_equal(x, y) for x, y in zip(data[:4], archive[:4], strict=True)):
        raise ValueError("Different archive positions or legal moves")
    q = data[4]
    targets = dict(blend=q, l1=teacher, archive=normalized(archive[4]))
    if not np.allclose(q, .8*teacher+.2*targets["archive"], atol=2e-6, rtol=0):
        raise ValueError("Unexpected blend")
    same = slots["blend"] == slots["l1"]
    flagged = ~same & ((grades["archive"][:, 0]-grades["l1"][:, 0]) >= 200)
    if (len(q), int(same.sum()), int(flagged.sum())) != (8192, 6529, 343):
        raise ValueError("Different board selection")
    if not np.array_equal(q.argmax(1), slots["blend"]) or not np.array_equal(teacher.argmax(1), slots["l1"]):
        raise ValueError("Reference choices differ")
    players = {}
    for key, player in fits.items():
        stop()
        model = rev2.load_model(player.weights)
        logits = np.concatenate([np.asarray(model(*(x[i:i+128] for x in data[:4]))[0])
                                 for i in range(0, len(q), 128)]).astype(np.float64)
        p, losses = measure(logits, targets, np.asarray(data[3]))
        if (not np.array_equal(p.argmax(1), slots[key])
                or abs(losses["blend"].mean()-records[key]["kl"]) > 1e-12):
            raise ValueError("Choices or measured policy loss changed")
        players[key] = p, losses
    results = {}
    masks = dict(all=np.ones_like(same), same=same, different=~same, flagged=flagged)
    for name, selected in masks.items():
        stop()
        results[name] = group(selected, targets, players, changes, distinct=name in ("different", "flagged"))
    return dict(role="development", seed=SEED, through=through, params=982_214, sources=sources,
                panel=meta["panel"], fits={k: p.identity() for k, p in fits.items()},
                draws=DRAWS, bootstrap=BOOT, groups=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--through", type=int, choices=(30, 60), required=True)
    parser.add_argument("--emphasis", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    report = run(work, args.through, emphasis=args.emphasis)
    name = "focus" if args.emphasis else f"{args.through}m"
    path = work/f"v64/scale-eval/book-{SEED}-probability-{name}.json"
    save(path, report)
    print(path, digest(path))


if __name__ == "__main__":
    main()
