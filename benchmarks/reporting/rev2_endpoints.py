"""Score finished Echo schedules on the V63 unseen panel without updating any weights."""

import argparse
from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from benchmarks.data import rev2_cache as cache
from benchmarks.data.teacher_cache import compiled_teacher, legal_targets
from benchmarks.evaluation.rev2_matches import L1, digest, l1_long, read, save
from benchmarks.reporting import rev2_generalization as general
from benchmarks.reporting.rev2_gate import MANIFEST
from benchmarks.training.rev2 import load_inputs, load_model
from benchmarks.training.scale_screen import evaluate


RESULTS = Path(__file__).resolve().parents[1] / "results"
PANEL = "10-11m"
DEV = "v59/panel/dev.npz"
PARAMS = {"book": 982214, "blunder": 469142}
SOURCES = ("size-generalization", "size-plan", "short", "sweep-screen", "transfer",
           "short-book-final", "short-blunder-final", "v61-first-seed", "v61-development")
SEEDS = {"book": {1: (6231,), 10: (6221, 6222, 6223, 6371, 6372)},
         "blunder": {1: (6111, 6112, 6231), 5: (6131, 6341, 6342, 6351, 6352),
                     10: (6211, 6212, 6213, 6361, 6362)}}


def endpoints(work, reports):
    """Use finished ordinary MLX schedules with the same ordered shards and targets."""
    plan = reports["size-plan"]
    for name in PARAMS:
        short = work / "v63/short" / plan["contract"] / name
        yield name, 1, short, reports["short"]["players"][name], "metal"
        for row in plan["players"][name]["10"]:
            path = work / "v61/runs/confirm" / f"{name}-candidate-{row['seed']}"
            yield name, 10, path, row, "metal" if name == "blunder" else "b200"
        base = "book-controls" if name == "book" else "short-b"
        for row in reports[f"short-{name}-final"]["players"]["echo"]["fits"]:
            path = work / "v63" / base / "models" / f"echo-{row['seed']}"
            yield name, 10, path, row, "metal" if name == "blunder" else "b200"
    for row in reports["v61-development"]["release"]["arms"]["echo"]["fits"]:
        path = work / "v61/runs/release" / f"blunder-echo-{row['seed']}"
        yield "blunder", 1, path, dict(seed=row["seed"], weights=row["weights_sha256"]), "metal"
    first = reports["v61-first-seed"]
    row = first["models"]["echo"]
    yield ("blunder", 5, work / "v61/runs/select/blunder-echo-6131",
           dict(seed=first["seed"], weights=row["weights"], metadata=row["meta"]), "metal")
    for source, arm, folder, prefix, device in (
        ("transfer", "l1_student", "studies/from-scratch", "blunder-l1_student", "metal"),
        ("sweep-screen", "echo", "fleet-sweep/models", "echo", "b200"),
    ):
        for row in reports[source]["players"][arm]["fits"]:
            yield "blunder", 5, work / "v63" / folder / f"{prefix}-{row['seed']}", row, device


def finished(folder, name, mark, row, shards):
    metadata = folder / "model.json"
    model = read(metadata)
    expected = dict(size=name, params=PARAMS[name], seed=row["seed"], variant="echo",
                    passes=2, positions=mark*1_000_000, steps=mark*1954, batch=512, warmup=256,
                    optimizer="muon", precision="bf16", blend=.8, weights_sha256=row["weights"])
    if (any(model.get(k) != v for k, v in expected.items()) or "schedule_positions" in model
            or model["shards"] != shards[:mark*2] or model.get("teacher_adjustment", "raw") != "raw"
            or len(model["shards"]) != mark*2 or "labels_sha256" in model or "teacher_export" in model
            or "schedule_steps" in model or "arm" in model
            or model.get("auxiliary", "none") != "none"):
        raise ValueError(f"Unexpected training schedule or sources in {folder}")
    # The 1M studies pin the released weights. Later reports also pin the training record.
    if mark != 1:
        cache.check(metadata, row["metadata"])
    return cache.check(folder / "model.safetensors", row["weights"])


def panel(work, reference, guard, name, *, scratch=None):
    if name == "v59":
        with np.load(cache.check(work / DEV, cache.PROTECTED[DEV])) as source:
            boards = {k: source[k] for k in cache.FIELDS}
    elif name == PANEL:
        raw, stamps, skipped = general.sample(work, guard)
        if (stamps != reference["ids"] or skipped != reference["skipped"]
                or reference["teacher"] != L1 or reference["training"] != MANIFEST
                or list(general.PANELS[PANEL]) != reference["panels"][PANEL]):
            raise ValueError("Unseen panel does not match the original sample")
        boards = raw[PANEL]
    else:
        raise ValueError("Unknown evaluation panel")
    teacher = cache.check(work / "v23/kilroy/weights.safetensors", L1)
    policy = compiled_teacher(l1_long(teacher, square_logits=True))
    target = legal_targets(policy, boards, batch=64, check=guard)
    with tempfile.TemporaryDirectory(dir=work / "v63/size" if scratch is None else scratch) as tmp:
        file = Path(tmp) / "panel.npz"
        np.savez(file, **boards, teacher=target)
        data = load_inputs(file, len(target), .8)
        data[4] = general.normalized(data[4])
    return data, boards["score"], general.normalized(target)


def roster(work, guard):
    files = {k: RESULTS / (k + ".json" if k.startswith("v61-") else f"v63-{k}.json") for k in SOURCES}
    reports = {k: read(p) for k, p in files.items()}
    reference = reports["size-generalization"]
    cache.check(files["size-plan"], reference["plan"])
    shards = read(cache.check(work / "v61/data/manifest20.json", MANIFEST))["shards"]
    records = [{k: item[k] for k in ("file", "rows", "sha256")} for item in shards]
    players = []
    for name, mark, folder, row, device in endpoints(work, reports):
        guard()
        weights = finished(folder, name, mark, row, records)
        players.append((name, mark, weights, device, row["seed"]))
    players.sort(key=lambda x: (x[0], x[1], x[4]))
    expected = sorted((n, m, s) for n, marks in SEEDS.items() for m, seeds in marks.items() for s in seeds)
    if ([(n, m, s) for n, m, _, _, s in players] != expected
            or len({digest(w) for _, _, w, _, _ in players}) != len(expected)):
        raise ValueError("Wrong roster or repeated weights")
    return players, reference, {k: digest(p) for k, p in files.items()}


def measure(work, guard, panel_name=PANEL):
    players, reference, sources = roster(work, guard)
    data, scores, teacher = panel(work, reference, guard, panel_name)
    target = data[4]
    out = {}
    for name, mark, weights, device, seed in players:
        guard()
        _, values = evaluate(load_model(weights), data, scores, 128)
        kl = general.divergence(values["loss"], target)
        row = dict(seed=seed, trained_on=device, weights=digest(weights),
                   kl=float(kl.mean()), ce=float(values["loss"].mean()),
                   target_agreement=float((values["pred"] == target.argmax(1)).mean()),
                   teacher_agreement=float((values["pred"] == teacher.argmax(1)).mean()))
        out.setdefault(name, {}).setdefault(str(mark), []).append(row)
        print(name, mark, seed, round(row["kl"], 6), flush=True)
    if panel_name == PANEL:
        for name, marks in out.items():
            original = reference["results"][name]["kl"]["10"][PANEL]
            confirmed = [r["kl"] for r in marks["10"] if r["seed"] < 6300]
            np.testing.assert_allclose(np.mean(confirmed), original, rtol=0, atol=2e-6)
    entropy = -(target * np.log(np.where(target > 0, target, 1.))).sum(1).mean()
    identity = {"development": cache.PROTECTED[DEV]} if panel_name == "v59" else {}
    return dict(sources=sources, panel=panel_name, **identity,
                boards=len(scores), device="cpu", teacher=L1, target_entropy=float(entropy),
                target_teacher_agreement=float((target.argmax(1) == teacher.argmax(1)).mean()),
                results=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=(PANEL, "v59"), default=PANEL)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    stops = [work / f"v{v}/control/STOP" for v in (27, 61, 62, 63)]

    def guard():
        if any(p.exists() for p in [*stops, work/"v61/STOP", work/"v63/size/STOP"]):
            raise SystemExit("Stop requested")

    result = measure(work, guard, args.panel)
    guard()
    save(args.out, result)


if __name__ == "__main__":
    main()
