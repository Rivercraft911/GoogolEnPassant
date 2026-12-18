"""Verify one size of the preregistered Rev 2 confirmation against a locked recipe."""
import argparse
import json
import math
from pathlib import Path

from benchmarks.evaluation.rev2_matches import aggregate, digest, read, save
from benchmarks.reporting.rev2_comparison import compare, paired
from benchmarks.reporting.rev2_replay import validate


LIMITS = {"blunder": 471028, "book": 999999}
PANELS = {"puzzles": (8192, .01), "wins": (1024, .02), "draws": (1024, .02)}
SCHEDULE = dict(positions=10_000_000, batch=512, steps=19540, warmup=256,
                optimizer="muon", precision="bf16")


def match_checks(result):
    runs = result["by_run"]
    if (result["cap"] != 320 or len(runs) != 3 or result["opening_families"] != 256 or result["games"] != 1536
            or any(r["games"] != 512 for r in runs)):
        raise ValueError("Expected three pairs of fits on 256 opening pairs")
    return dict(score=result["observed_score_bounds"][0] >= .55,
                lower_bound=result["paired_bootstrap_95pct"][0] > .5,
                seed_majority=sum(r["observed_score_bounds"][0] > .5 for r in runs) >= 2)


def differences(a, b, count, margin):
    """Align by case, keep all seeds together and flag intervals spanning the margin."""
    if len(a) != 3 or len(b) != 3:
        raise ValueError("Expected three results per arm")
    cases = sorted(a[0])
    if len(cases) != count or any(sorted(x) != cases for x in [*a, *b]):
        raise ValueError("Confirmation cases differ")

    def values(arm):
        return [[row[key] for key in cases] for row in arm]

    x, y = values(a), values(b)
    result = paired(x, y)
    return dict(**result, candidate_totals=list(map(sum, x)), reference_totals=list(map(sum, y)),
                margin=margin, within_margin=result["change"] >= -margin,
                lower_clears_margin=result["ci95"][0] >= -margin)


def check_record(record, recipe, size, seed, shards, dev):
    if recipe.get("label_manifest") is not None:
        from benchmarks.data.rev2_labels import bind
        if not recipe.get("labels_sha256") or not recipe["blend"]:
            raise ValueError("A locked external teacher requires a pinned manifest")
        teacher, _ = bind(recipe["label_manifest"], shards, recipe["labels_sha256"])
    else:
        teacher = {}
    if (any(record.get(k) != teacher.get(k) for k in ("labels_sha256", "teacher_export"))
            or record.get("labels_sha256") != recipe.get("labels_sha256")):
        raise ValueError("Wrong teacher for the locked trial")
    auxiliary = recipe.get("auxiliary", "none")
    weight = None
    if auxiliary == "regret":
        from benchmarks.training.rev2_regret import WEIGHT
        weight = WEIGHT
    if (auxiliary not in ("none", "regret") or recipe.get("auxiliary_weight", weight) != weight
            or recipe["method"] == "permute"):
        raise ValueError("Control or unregistered objective cannot qualify")
    expected = dict(**SCHEDULE, size=size, seed=seed, shards=shards, dev_sha256=dev,
                    variant=recipe["variant"], blend=recipe["blend"], inference="rev2")
    for key, value in expected.items():
        if record[key] != value:
            raise ValueError(f"Unexpected {key} for {size} seed {seed}")
    if (record.get("teacher_adjustment", "raw") != recipe["method"]
            or record.get("auxiliary", "none") != auxiliary
            or record.get("auxiliary_weight") != weight
            or "arm" in record
            or record.get("order_seed", seed) != seed
            or record["passes"] != (3 if recipe["variant"] == "repeat" else 2)
            or not 0 < record["params"] <= LIMITS[size]):
        raise ValueError("Wrong label method or model size")
    if recipe["method"] == "fade":
        shares = [row["teacher_share"] for row in record["curve"]]
        factors = [1.] * 10 + [.9, .7, .5, .3, .1] + [0.] * 5
        if len(shares) != 20 or any(not math.isclose(x, recipe["blend"] * y)
                                    for x, y in zip(shares, factors)):
            raise ValueError("Wrong teacher schedule")


def inputs(root, spec, size):
    seeds = spec["seeds"][size]
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(type(s) != int or s < 0 for s in seeds):
        raise ValueError("Expected three distinct seeds")
    book = root / "openings" / f"{size}.json"
    manifest = root / "data/manifest20.json"
    if digest(book) != spec["openings"][size] or digest(manifest) != spec["manifest_sha256"]:
        raise ValueError("Wrong opening book or training manifest")
    data = read(manifest)
    shards = [{k: item[k] for k in ("file", "sha256", "rows")} for item in data["shards"]]
    if (len(shards) != 20 or any(item["rows"] != 500000 for item in shards)
            or len({s["sha256"] for s in shards}) != 20):
        raise ValueError("Expected twenty different 500K shards")
    return seeds, book, shards, data["dev"]


def grade(work, contract, size, out):
    root = work / "v61"
    spec = read(contract)
    seeds, book, shards, dev = inputs(root, spec, size)
    arms = dict(candidate=spec["candidate"], archive=dict(variant="echo", blend=0., method="raw"))
    folders = {arm: [root / "runs/confirm" / f"{size}-{arm}-{s}" for s in seeds] for arm in arms}
    development = compare(folders["candidate"], folders["archive"])
    out.mkdir(parents=True, exist_ok=True)
    games = aggregate([root / "matches/confirm" / f"{size}-{s}" for s in seeds], book, out / "matches")
    checks = match_checks(games)
    panels = {arm: [] for arm in arms}
    files = []
    for i, seed in enumerate(seeds):
        for arm, recipe in arms.items():
            folder = folders[arm][i]
            meta = folder / "model.json"
            record = read(meta)
            check_record(record, recipe, size, seed, shards, dev)
            game = games["by_run"][i]
            opponent = game["candidate" if arm == "candidate" else "opponent"]
            if (opponent["metadata_sha256"] != digest(meta)
                    or opponent["weights_sha256"] != record["weights_sha256"]):
                raise ValueError("Match used different weights")
            report = root / "guards/confirm" / (folder.name + ".json")
            raw = read(report)
            if raw["weights_sha256"] != record["weights_sha256"]:
                raise ValueError("Panel used different weights")
            panels[arm].append(validate(work, raw))
            files.append(dict(seed=seed, arm=arm, weights=record["weights_sha256"],
                              metadata=digest(meta), report=digest(report)))
            print("Replayed", folder.name, flush=True)
    scores = {}
    for metric, (count, margin) in PANELS.items():
        scores[metric] = differences([r[metric] for r in panels["candidate"]],
                                     [r[metric] for r in panels["archive"]], count, margin)
        checks[metric] = scores[metric]["within_margin"]
    match_keys = ("score", "games", "wins", "draws", "losses", "incomplete",
                  "observed_score_bounds", "paired_bootstrap_95pct")
    match = {k: games[k] for k in match_keys}
    match["by_seed"] = [dict(seed=s, **{k: r[k] for k in match_keys})
                        for s, r in zip(seeds, games["by_run"], strict=True)]
    result = dict(size=size, contract_sha256=digest(contract), checks=checks,
                  passed=all(checks.values()), match=match, guardrails=scores,
                  uncertain=[k for k, r in scores.items() if r["within_margin"] and not r["lower_clears_margin"]],
                  development=development, match_sha256=digest(out / "matches/summary.json"), inputs=files)
    save(out / "report.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "contract", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--size", choices=tuple(LIMITS), required=True)
    result = grade(**vars(p.parse_args()))
    print(json.dumps({k: result[k] for k in ("checks", "uncertain", "match", "guardrails")}, indent=2))


if __name__ == "__main__":
    main()
