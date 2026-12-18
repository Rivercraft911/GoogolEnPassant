"""Replay the three completed Rev 2 secondary stages without loading players.

    python -m benchmarks.reporting.rev2_secondary --size blunder --work ../work \
        --contract CONTRACT --contract-sha256 PIN --grade REPORT_JSON --out SECONDARY_JSON

Use the primary rev2_gate report for this size, regardless of its pass or fail
decision. All intervals are descriptive and conditional on these six fits.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import chess
import numpy as np

from benchmarks.data import rev2_suites as suites
from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_openings import SIZES
from benchmarks.evaluation import rev2_matches as matches
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_gate as gate
from benchmarks.training.rev2_question import BOOKS, RELEASES


ARMS = ("candidate", "archive")
NODES = {"stockfish-64": 64, "stockfish-1024": 1024}
RIVALS = ("release", "pawn", "l1", *NODES)
V1 = {"blunder": ("echo", 469142, 61_000_000), "book": ("book_echo", 982214, 30_000_000)}
RULES = "Greedy first maximum, queen promotions, immediate draw claims, no search"
ENGINE_RULES = ("Greedy neural player with queen promotions, unrestricted Stockfish opponent, "
                "immediate draw claims")
SCORES = ("games", "wins", "draws", "losses", "incomplete", "score", "observed_score_bounds",
          "paired_bootstrap_95pct")


def stamp(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid SHA-256 receipt")
    return value


def identities(spec, pin, grade, size):
    """Rebuild the two match seats per seed from the independently graded fits."""
    seeds = gate.SEEDS[size]
    dev = grade["development"]
    if (spec["seeds"] != gate.SEEDS or spec["schedule"] != gate.SCHEDULE or spec["limits"] != gate.LIMITS
            or spec["snapshots"] != gate.SNAPSHOTS or spec["manifest_sha256"] != gate.MANIFEST
            or spec["suites_sha256"] != gate.SUITES or spec["releases"] != RELEASES
            or grade["size"] != size or grade["contract_sha256"] != pin or dev["seeds"] != seeds
            or grade["backend"] != spec["backends"][size] or dev["dev_sha256"] != grade["backend"]["dev_sha256"]
            or dev["positions"] != gate.SCHEDULE["positions"]):
        raise ValueError("Different confirmation or primary grade")
    rows = grade["inputs"]
    files = {(r["arm"], r["seed"]): r for r in rows}
    if (len(rows) != 6 or set(files) != {(arm, s) for arm in ARMS for s in seeds}
            or any(len({stamp(r[k]) for r in rows}) != 6 for k in ("weights", "metadata"))):
        raise ValueError("Expected six distinct graded checkpoints")
    nominee = spec["candidate"]
    if not nominee.get("labels_sha256") and spec["teacher_sha256"] != (matches.L1 if nominee["blend"] else None):
        raise ValueError("Unexpected teacher in frozen contract")
    result = {}
    for arm, recipe in zip(ARMS, (nominee, gate.ARCHIVE), strict=True):
        summary = dev["candidate" if arm == "candidate" else "reference"]
        params, variant = summary["params"], recipe["variant"]
        if (type(params) is not int or not 0 < params <= gate.LIMITS[size]
                or variant == "echo" and params != V1[size][1] or not re.fullmatch(r"[a-z0-9_]+", variant)
                or type(recipe["blend"]) not in (float, int) or not 0 <= recipe["blend"] <= 1
                or recipe["method"] not in ("raw", "fade")
                or recipe.get("auxiliary", "none") not in ("regret", "none")
                or summary["weights"] != [files[arm, s]["weights"] for s in seeds]
                or summary["variant"] != variant or summary["blend"] != recipe["blend"]
                or summary["teacher_adjustment"] != recipe["method"]):
            raise ValueError(f"Unexpected {arm} in primary grade")
        extra = {}
        if recipe["method"] == "fade":
            extra["teacher_adjustment"] = "fade"
        if recipe.get("auxiliary") == "regret":
            if type(recipe["auxiliary_weight"]) not in (float, int):
                raise ValueError("Expected a numeric auxiliary weight")
            extra.update(auxiliary="regret", auxiliary_weight=recipe["auxiliary_weight"])
        if recipe.get("labels_sha256"):
            extra.update(labels_sha256=stamp(recipe["labels_sha256"]),
                         teacher_export=stamp(spec["teacher_sha256"]))
        if any(summary.get(k) != extra.get(k) for k in
               ("auxiliary", "auxiliary_weight", "labels_sha256", "teacher_export")):
            raise ValueError(f"Different {arm} supervision")
        result[arm] = [
            dict(inference="rev2", size=size, seed=s, params=params, variant=variant, blend=summary["blend"],
                 passes=3 if variant == "repeat" else 2, positions=dev["positions"], batch=gate.SCHEDULE["batch"],
                 steps=gate.SCHEDULE["steps"], weights_sha256=files[arm, s]["weights"],
                 metadata_sha256=files[arm, s]["metadata"], **extra) for s in seeds]
    return result


def opponents(size, release, engine):
    """Only the release sidecar digest and engine display strings come from match records."""
    name, params, seen = V1[size]
    result = dict(release=dict(inference=name, params=params, seen=seen, seed=2701,
                               weights_sha256=RELEASES[size], metadata_sha256=stamp(release["metadata_sha256"])),
                  pawn=dict(inference="Pawn", params=942057, weights_sha256=matches.PAWN),
                  l1=dict(inference="L1-long", params=981889, weights_sha256=matches.L1))
    if (not re.fullmatch(r"Stockfish 19(?: [A-Za-z0-9._+ -]+)?", engine["name"])
            or not re.fullmatch(r"[A-Za-z0-9._+-]+\.nnue", engine["eval_file"])):
        raise ValueError("Expected Stockfish 19 and a named evaluation network")
    for key, nodes in NODES.items():
        result[key] = dict(inference="stockfish", binary_sha256=suites.STOCKFISH, nodes=nodes,
                           name=engine["name"], eval_file=engine["eval_file"], new_game_per_move=True,
                           options={"Threads": 1, "Hash": 1, "SyzygyProbeLimit": 0,
                                    "Skill Level": 20, "UCI_LimitStrength": False})
    return result


def books(root, spec):
    primary = read(check(root / "openings/manifest.json", suites.PRIMARY))["splits"]["transfer"]
    extra = read(check(root / "suites/manifest.json", gate.SUITES))
    if (primary["sha256"] != spec["openings"]["transfer"] or extra["primary"] != suites.PRIMARY
            or extra["engine"] != suites.STOCKFISH or set(extra["suites"]) != set(BOOKS)):
        raise ValueError("Unexpected opening manifests")
    result = {}
    for name, item in {"transfer": primary, **extra["suites"]}.items():
        transfer = name == "transfer"
        path = root / ("openings" if transfer else "suites") / f"{name}.json"
        lines = matches.book(check(path, item["sha256"]))
        count = SIZES["transfer"] if transfer else suites.COUNT
        families = [suites.key_at(line, 4) for line in lines]
        groups = Counter(families)
        if (item["count"] != count or len(lines) != count
                or transfer and (len(groups) != count or [len(line) for line in lines] != [12, 8] * (count // 2))
                or not transfer and (len(groups) != item["families"]
                                     or max(groups.values()) != item["largest_family"])):
            raise ValueError(f"Unexpected {name} count or families")
        result[name] = item["sha256"], lines, families
    if len({b[0] for b in result.values()}) != 4:
        raise ValueError("Repeated opening suite")
    return result


def opening_bounds(games):
    """Average both colors within each opening. An unresolved result spans a full point."""
    values = []
    for g in games:
        white = int(g["candidate_white"])
        point = {"1-0": white, "0-1": 1 - white, "1/2-1/2": .5, "*": None}[g["result"]]
        values.append((0., 1.) if point is None else (point, point))
    return np.asarray(values).reshape(-1, 2, 2).mean(1)


def paired_change(candidate, archive, families, seeds):
    """Subtract the opposite endpoints before resampling. Never resample the seeds."""
    if candidate.shape != archive.shape or candidate.shape != (3, len(families), 2) or len(seeds) != 3:
        raise ValueError("Expected matched opening bounds for three seeds")
    delta = candidate - archive[..., ::-1]
    return dict(bounds=delta.mean((0, 1)).tolist(), grouped=matches.grouped_interval(delta.mean(0), families),
                by_seed=[dict(seed=s, bounds=x.mean(0).tolist(), grouped=matches.grouped_interval(x, families))
                         for s, x in zip(seeds, delta, strict=True)])


def exact(a, b):
    # Python equality alone treats a changed boolean option as an equal integer.
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def pooled(folder, book, first, second, protocol, *, suite=False):
    """Reconstruct rev2_matches.aggregate in memory. Never create a missing run or pool."""
    sha, lines, families = book
    rows, runs, by_seed = [], [], []
    for player, rival in zip(first, second, strict=True):
        path = folder / str(player["seed"])
        rules = ENGINE_RULES if rival["inference"] == "stockfish" else RULES
        manifest = dict(**protocol, candidate=player, opponent=rival, openings_sha256=sha, rules=rules)
        if not exact(read(path / "manifest.json"), manifest):
            raise ValueError(f"Different match inputs for {path}")
        games, summary = matches.blocks(path, lines, manifest)
        receipt = digest(path / "summary.json")
        rows.append(dict(summary_sha256=receipt, **summary))
        runs.append(games)
        by_seed.append(dict(seed=player["seed"], summary_sha256=receipt, **{k: summary[k] for k in SCORES}))
    pooled = matches.summarize(runs, families=families if suite else None)
    if suite:
        pooled["grouped"]["plies"] = 4
    file = folder / "pooled/summary.json"
    expected = dict(**pooled, openings_sha256=sha, cap=protocol["cap"], by_run=rows)
    if not exact(read(file), expected):
        raise ValueError(f"Stale or incomplete pooled summary for {folder.name}")
    bounds = np.stack([opening_bounds(games) for games in runs])
    for item, scores in zip(by_seed, bounds, strict=True):
        item["grouped"] = matches.grouped_interval(scores, families)
    grouped = pooled["grouped"] if suite else matches.grouped_interval(bounds.mean(0), families)
    return dict(summary_sha256=digest(file), by_seed=by_seed, grouped=grouped,
                **{k: pooled[k] for k in SCORES}), bounds


def report(work, contract, contract_sha256, grade, size):
    spec = gate.contract_data(contract, stamp(contract_sha256))
    grade_sha = digest(grade)
    players = identities(spec, contract_sha256, read(grade), size)
    root = work / "v61"
    paths = {(name, arm): root / "matches/transfer" / f"{prefix}-{name}" for name in RIVALS
             for arm, prefix in (("candidate", size), ("archive", f"{size}-archive"))}
    direct = {name: root / "matches/suites" / f"{size}-{name}" for name in BOOKS}
    for folder in (*paths.values(), *direct.values()):
        if not (folder / "pooled/summary.json").is_file():
            raise FileNotFoundError(folder / "pooled/summary.json")
    starts = books(root, spec)
    seeds = gate.SEEDS[size]

    def first(name):
        return read(paths[name, "candidate"] / str(seeds[0]) / "manifest.json")

    release = first("release")
    rivals = opponents(size, release["opponent"], first("stockfish-64")["opponent"])
    if not re.fullmatch(r"[0-9][A-Za-z0-9._+-]*", release["mlx"]):
        raise ValueError("Invalid MLX version")
    protocol = dict(cap=320, device="cpu", mlx=release["mlx"], python_chess=chess.__version__,
                    block_size=matches.BLOCK)
    transfer, head_to_head = {}, {}
    for name in RIVALS:
        scores = {}
        item = transfer[name] = dict(opponent=rivals[name])
        for arm in ARMS:
            item[arm], scores[arm] = pooled(paths[name, arm], starts["transfer"], players[arm],
                                            [rivals[name]] * 3, protocol)
        item["candidate_minus_archive"] = paired_change(scores["candidate"], scores["archive"],
                                                        starts["transfer"][2], seeds)
        print("Verified", size, name, flush=True)
    for name, path in direct.items():
        score, _ = pooled(path, starts[name], players["candidate"], players["archive"], protocol, suite=True)
        head_to_head[name] = dict(openings_sha256=starts[name][0], openings=len(starts[name][1]), **score)
        print("Verified", size, name, flush=True)
    check(grade, grade_sha)
    check(contract, contract_sha256)
    return dict(size=size, seeds=seeds, contract_sha256=contract_sha256, grade_sha256=grade_sha,
                players=players, teacher_sha256=spec["teacher_sha256"], protocol=protocol,
                bootstrap_seed=matches.SEED, bootstrap_replicates=matches.DRAWS, group_plies=4,
                method="Average colors and seeds within each start. Grouped intervals resample whole four-ply "
                       "families. Caps span zero to one. Intervals condition on these fits. Suites score the "
                       "candidate against the matched archive. Secondary results do not affect qualification.",
                openings_manifest_sha256=suites.PRIMARY,
                transfer_openings_sha256=starts["transfer"][0], transfer_openings=len(starts["transfer"][1]),
                suites_sha256=gate.SUITES, transfer=transfer, suites=head_to_head)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "contract", "grade", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--contract-sha256", required=True)
    p.add_argument("--size", choices=tuple(gate.SEEDS), required=True)
    args = vars(p.parse_args(argv))
    out = args.pop("out")
    result = report(**args)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, result)
    print("Saved", out, digest(out))


if __name__ == "__main__":
    main()
