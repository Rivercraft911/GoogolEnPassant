"""Compare learning speed, moves and games for the two-million-position geometry fits."""

import argparse
from functools import partial
from pathlib import Path

import chess
import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as panels, rev2_matches as arena, v64_endpoints as dev
from benchmarks.evaluation.rev2_league import RIVALS, opening_book
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_endpoints, v64_early, v64_panels
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.reporting.rev2_endpoint_games import paired_change
from benchmarks.reporting.rev2_generalization import divergence
from benchmarks.selfplay.half_arena import choices
from benchmarks.training import v64_geometry as study
from benchmarks.training.scale_screen import evaluate


def players(work, root, keys):
    if tuple(keys) not in (study.KEYS[:2], study.KEYS):
        raise ValueError("Expected the primary comparison or all shapes")
    design, shards, timing = study.protocol(work)
    if read(root/"study.json") != design:
        raise ValueError("Changed experiment")
    fits = {}
    for key in keys:
        folder = root/key
        spec = study.setup(key, shards, timing[key]["params"])
        row = read(folder/"model.json")
        study.verify(spec, row)
        progress = read(folder/"progress.json")
        if (progress["spec"] != spec or progress["curve"] != row["curve"] or read(folder/"request.json") != spec
                or [r["order"] for r in row["curve"]] != [study.rev2_prefix._order_hash(spec, i)
                                                         for i in range(len(shards))]):
            raise ValueError("Training and completion disagree")
        path = check(folder/"model.safetensors", row["weights_sha256"])
        fits[key] = dev.Fit(path, row, dict(metadata=digest(folder/"model.json"),
                                            progress=digest(folder/"progress.json")))
    if len({f.row["weights_sha256"] for f in fits.values()}) != len(keys):
        raise ValueError("Same weights under two names")
    return fits, design


def price(fits, archive):
    prices = {}
    for key, fit in fits.items():
        row = fit.row
        labels = archive[:len(row["shards"])]
        if (len(labels) != len(row["curve"]) or any(l["sha256"] != b["sha256"] for l, b in
                                                     zip(labels, row["shards"], strict=True))
                or any(not 0 < item["seconds"] < np.inf for item in labels)):
            raise ValueError("Wrong labels or timing")
        seconds = sum(item["seconds"] for item in labels)
        steps = [r["train_s"] for r in row["curve"]]
        if not all(0 < s < np.inf for s in steps) or row["train_s"] != sum(steps):
            raise ValueError("Invalid student time")
        prices[key] = dict(teacher_s=seconds, student_s=sum(steps), combined_s=seconds+sum(steps),
                           train_rate=row["positions"]/sum(steps), block_s=steps)
    ref = prices["reference"]
    for record in prices.values():
        record.update(student_speedup=ref["student_s"]/record["student_s"],
                      standalone_speedup=ref["combined_s"]/record["combined_s"],
                      block_ratios=[a/b for a, b in zip(ref["block_s"], record["block_s"], strict=True)])
    return prices


def agent(player, model, stop):
    def choose(boards):
        stop()
        return list(choices(model, boards))
    info = {k: player.row[k] for k in ("inference", "size", "variant", "shape", "passes", "params",
                                      "seed", "positions", "blend", "batch", "steps", "weights_sha256")}
    return choose, dict(**info, metadata_sha256=player.sources["metadata"])


def match(dest, first, second, starts, sha, families, stop, expected):
    """Use the ordinary CPU arena with an explicit model factory for these shapes."""
    choose, player = first
    play, opponent = second
    manifest = dict(candidate=player, opponent=opponent, openings_sha256=sha, cap=dev.CAP,
                    device="cpu", mlx=mx.__version__, python_chess=chess.__version__, block_size=arena.BLOCK,
                    rules=dev.RULES)
    stop()
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest/"manifest.json").exists() and any(dest.iterdir()):
        raise ValueError("Unidentified match data")
    save(dest/"manifest.json", manifest)
    lines = arena.book(check(starts, sha))
    if not (dest/"summary.json").exists():
        arena.blocks(dest, lines, manifest, (choose, play))
    return dev.verify(dest, check(starts, sha), dest/"pooled", *expected, families, stop)


def contrasts(fits, anchor, extra):
    if study.INNER in fits and anchor == "reference":
        yield study.INNER, study.KEYS[1]
    for key, other in extra:
        if key == other or other == anchor or key not in fits or other not in fits:
            raise ValueError("Unexpected secondary comparison")
        yield key, other


def games(work, root, fits, models, stop, *, anchor="reference", extra=(), prior=None):
    starts, sha, families = opening_book(work, "final")
    if (len(families), len(set(families))) != (96, 50):
        raise ValueError("Different development book")
    students = {k: arena.load(f.weights) if k == "ordinary" else agent(f, models[k], stop)
                for k, f in fits.items()}
    rivals = {k: arena.load(check(work/RIVALS[k][0], RIVALS[k][1])) for k in ("l1", "pawn")}
    scores, direct, shifts, arrays = {}, {}, {}, {}

    def play(folder, player, opponent, expected):
        if prior and folder.name in prior:
            source = prior[folder.name]
            if source.name != folder.name or not (source/"summary.json").is_file():
                raise ValueError("Missing prior game records")
            return dev.verify(source, check(starts, sha), folder/"pooled", *expected, families, stop)
        return match(folder, player, opponent, starts, sha, families, stop, expected)

    for key, player in students.items():
        scores[key] = {}
        for rival, opponent in rivals.items():
            folder = root/"games"/f"{key}-vs-{rival}"
            if key == "ordinary":
                folder = work/"v64/scale-eval/matches"/str(study.SEED)/f"2m-vs-{rival}"
                scores[key][rival], arrays[key, rival] = dev.verify(
                    folder, check(starts, sha), folder/"pooled", fits[key], RIVALS[rival][1], families, stop)
            else:
                if anchor == "ordinary" and not (folder/"summary.json").is_file():
                    raise ValueError("Run the matched geometry evaluations first")
                scores[key][rival], arrays[key, rival] = play(folder, player, opponent,
                                                             (fits[key], RIVALS[rival][1]))
            print(folder.name, scores[key][rival]["observed_score_bounds"], flush=True)
        if key != anchor:
            folder = root/"games"/f"{key}-vs-{anchor}"
            direct[key], _ = play(folder, player, students[anchor], (fits[key], fits[anchor]))
            print(folder.name, direct[key]["observed_score_bounds"], flush=True)
            shifts[key] = {r: paired_change(arrays[key, r], arrays[anchor, r], families) for r in rivals}
    for key, other in contrasts(fits, anchor, extra):
        tag = f"{key}-vs-{other}"
        direct[tag], _ = play(root/"games"/tag, students[key], students[other], (fits[key], fits[other]))
        print(tag, direct[tag]["observed_score_bounds"], flush=True)
        shifts[tag] = {r: paired_change(arrays[key, r], arrays[other, r], families) for r in rivals}
    rows = [r for group in scores.values() for r in group.values()] + list(direct.values())
    totals = {k: sum(r[k] for r in rows) for k in ("attempted", "completed", "incomplete")}
    return dict(scores=scores, direct=direct, changes=shifts, openings=sha, starts=len(families),
                families=len(set(families)), group_plies=4, bootstrap_seed=arena.SEED,
                bootstrap_replicates=arena.DRAWS, cap=dev.CAP, **totals)


def cached(model, player, evaluator, dest, protocol):
    """Cache per-case decisions on the SSD under the exact player and test identities."""
    identity = dict(protocol=panels.stamp(protocol), **player.identity())
    folder = dest/panels.stamp(identity)
    folder.mkdir(exist_ok=True, parents=True)
    output = folder/"cases.json"
    if not output.exists():
        summary, data = evaluator(model)
        record = dict(identity=identity, cases=data, summary=summary)
        save(output, dict(record=record, sha256=panels.stamp(record)))
    contents = read(output)
    record = contents["record"]
    if record["identity"] != identity or contents["sha256"] != panels.stamp(record):
        raise ValueError("Changed development results")
    return record["cases"], digest(output)


def evaluate_models(work, root, fits, models, stop, *, anchor="reference", extra=()):
    checks = panels.panels(work)
    data, scores, teacher = rev2_endpoints.panel(work, None, stop, "v59", scratch=root)
    target = data[4]
    if len(target) != 8192:
        raise ValueError("Unexpected scaling panel")
    protocol = dict(sources=panels.SOURCES, checks=digest(Path(panels.__file__)), device="cpu",
                    mlx=mx.__version__, chess=chess.__version__, numpy=np.__version__)
    reports, arrays, differences = {}, {}, {}
    for k, model in models.items():
        stop()
        measurements, hashes = {}, {}
        for field, evaluate_panel in checks.items():
            stop()
            values, hashes[field] = cached(model, fits[k], evaluate_panel, root/"panels"/field, protocol)
            measurements.update(values)
        summary = v64_panels.summarize(measurements)
        _, raw = evaluate(model, data, scores, 128)
        kl = divergence(raw["loss"], target)
        arrays[k] = dict(**measurements, kl=kl)
        shape = study.shape("reference") if k == "ordinary" else fits[k].row["shape"]
        reports[k] = dict(**fits[k].identity(), params=fits[k].row["params"], shape=shape,
                          checks=hashes, stats=summary, kl=float(kl.mean()),
                          teacher_agreement=float((raw["pred"] == teacher.argmax(1)).mean()),
                          target_agreement=float((raw["pred"] == target.argmax(1)).mean()))
        print(k, reports[k]["kl"], summary, flush=True)
        if k != anchor:
            differences[k] = {name: paired([x], [arrays[anchor][name]]) for name, x in arrays[k].items()}
    for key, other in contrasts(fits, anchor, extra):
        differences[f"{key}-vs-{other}"] = {
            name: paired([x], [arrays[other][name]]) for name, x in arrays[key].items()}
    return dict(fits=reports, comparisons=differences, protocol=protocol)


def guard(work, root):
    study.base.guard(work, root)
    dev.guard(work)


def ordinary_player(work, design, fits):
    donor, _ = v64_early.directories(work, study.SEED, 2)
    original = v64_early.endpoint(work, study.SEED, 2, dev.finished(work, donor))
    row = original.row
    if row["init"] != design["init"] or row["params"] != fits["reference"].row["params"]:
        raise ValueError("Different reference initialization")
    fields = ("positions", "blend", "warmup", "seed", "batch", "steps", "shards", "precision", "passes")
    for item in fits.values():
        if (any(row[k] != item.row[k] for k in fields)
                or [r["order"] for r in row["curve"]] != [r["order"] for r in item.row["curve"]]):
            raise ValueError("Different ordinary training order or recipe")
    return original


def run(work, keys, *, ordinary=False):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work/"v64/geometry"/str(study.SEED)
    stop = partial(guard, work, root)
    stop()
    fits, design = players(work, root, keys)
    path = check(work/"v63/scale-cache/manifest20.json", design["source"]["manifest"])
    costs = price(fits, read(path)["shards"])
    models = {k: study.load(p.weights) for k, p in fits.items()}
    anchor = "ordinary" if ordinary else "reference"
    if ordinary:
        old = read(root/"all.json")
        early = read(work/"v64/scale-eval"/f"book-{study.SEED}-early-games.json")
        if old["study"] != digest(root/"study.json") or early["seed"] != study.SEED:
            raise ValueError("Other experiment or seed")
        original = ordinary_player(work, design, fits)
        fits = {"ordinary": original, **fits}
        models = {"ordinary": study.rev2.load_model(original.weights), **models}
        costs = None
    panels_result = evaluate_models(work, root, fits, models, stop, anchor=anchor)
    results = games(work, root, fits, models, stop, anchor=anchor)
    if ordinary and (results["scores"] != {"ordinary": early["games"]["scores"]["2"], **old["games"]["scores"]}
                     or any(panels_result["fits"][k] != v for k, v in old["fits"].items())):
        raise ValueError("Existing results changed")
    stop()
    return dict(role="development", seed=study.SEED, primary=study.KEYS[1], anchor=anchor, positions=2_000_000,
                study=digest(root/"study.json"), timing=study.TIMING, regional=study.REGIONS, costs=costs,
                games=results, **panels_result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--ordinary", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    keys = study.KEYS if args.all or args.ordinary else study.KEYS[:2]
    result = run(work, keys, ordinary=args.ordinary)
    name = "ordinary" if args.ordinary else "all" if args.all else "primary"
    out = work/"v64/geometry"/str(study.SEED)/(name+".json")
    save(out, result)
    print(out, digest(out))


if __name__ == "__main__":
    main()
