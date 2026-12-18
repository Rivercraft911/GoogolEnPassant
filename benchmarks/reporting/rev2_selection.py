"""Join complete V63 leagues and public panels for two matched training seeds.

The output retains score bounds, grouped intervals, both seeds, checkpoint hashes
and per-model costs. It never reads or substitutes a confirmation result.
"""

import argparse
from pathlib import Path

from benchmarks.evaluation import rev2_league as league
from benchmarks.evaluation.rev2_dev_checks import stamp
from benchmarks.evaluation.rev2_matches import read, digest, save


def checkpoint(path):
    row, _, fingerprint = league.model(path)
    if "schedule_positions" in row:
        parent, _, stamp = league.model(path.parent)
        last = row["curve"][-1]
        if (row["seed"] != parent["seed"] or row["schedule_positions"] != parent["positions"]
                or row["schedule_steps"] != parent["steps"] or last["positions"] != row["positions"]
                or last["step"] != row["steps"] or last["dev"] != row["dev"]
                or last["snapshot_sha256"] != fingerprint):
            raise ValueError("Inconsistent snapshot or parent schedule")
        return dict(metadata=fingerprint, weights=row["weights_sha256"], seed=row["seed"],
                    dev=row["dev"], training_s=sum(r["train_s"] for r in row["curve"]),
                    parent=stamp, schedule_positions=parent["positions"])
    out = dict(metadata=fingerprint, weights=row["weights_sha256"], seed=row["seed"],
               dev=row["dev"], training_s=row["train_s"],
               checkpoints=[dict(positions=r["positions"], dev=r["dev"]) for r in row["curve"]
                            if r["positions"] in row.get("snapshots", [])])
    receipt = path / "cost.json"
    if receipt.exists():
        cost = read(receipt)
        if (read(path / "receipt.json") != {"cost.json": digest(receipt), "model.json": fingerprint}
                or cost["metrics"]["weights"] != row["weights_sha256"] or cost["job"]["seed"] != row["seed"]):
            raise ValueError("Mismatched worker identity")
        out.update(device=cost["device"], fit_s=cost["metrics"]["fit_s"],
                   worker_s=cost["elapsed_s"], concurrent_seeds=cost.get("shared_seeds"))
    return out


def metric(folder, key, result, request):
    """Check the pooled result against the exact players and opening list."""
    a, b = key.split("-vs-")
    path = folder / key / "pooled/summary.json"
    pooled = read(path)
    if (pooled["openings_sha256"] != request["openings_sha256"] or pooled["grouped"] != result["grouped"]
            or pooled["grouped"]["plies"] != 4 or pooled["observed_score_bounds"] != result["bounds"]
            or result["by_seed"] != [r["observed_score_bounds"] for r in pooled["by_run"]]):
        raise ValueError(f"Different pooled summary for {key}")
    for seed, record in zip(request["seeds"], pooled["by_run"], strict=True):
        if record["summary_sha256"] != digest(folder / key / str(seed) / "summary.json"):
            raise ValueError("Modified seed result")
        for role, name in (("candidate", a), ("opponent", b)):
            if name in request["models"]:
                if record[role]["metadata_sha256"] != request["models"][name][str(seed)]:
                    raise ValueError("Different matchup")
            else:
                if name not in league.RIVALS:
                    raise ValueError("Unknown opponent")
                if name == "stockfish64" and record[role].get("nodes") != 64:
                    raise ValueError("Different engine budget")
                label = "binary_sha256" if name == "stockfish64" else "weights_sha256"
                if record[role][label] != league.RIVALS[name][1]:
                    raise ValueError("Different fixed opponent")
    counts = {k: pooled[k] for k in ("wins", "draws", "losses", "incomplete")}
    if sum(counts.values()) != pooled["games"]:
        raise ValueError("Missing games")
    score = dict(**counts, games=pooled["games"], interval=pooled["grouped"]["paired_bootstrap_95pct"],
                 bounds=result["bounds"], by_seed=result["by_seed"], receipt=digest(path))
    if "gain_vs_control" in result:
        gain = result["gain_vs_control"]
        score["change"] = dict(bounds=gain["bounds"], by_seed=gain["by_seed"],
                              interval=gain["grouped"]["paired_bootstrap_95pct"])
    return score


def add_matches(work, report, folder, book, stages):
    request = read(folder / "request.json")
    _, opening_id, families = league.opening_book(work, book)
    expected = {k: {str(v["seed"]): v["metadata"] for v in r["fits"]} for k, r in report["players"].items()}
    if (request["control"] != report["control"] or request["seeds"] != report["seeds"]
            or request["models"] != expected or request["openings_sha256"] != opening_id or request["book"] != book):
        raise ValueError("Different roster or opening book")
    summary = dict(book=book, starts=len(families), families=len(set(families)),
                   request=digest(folder / "request.json"), scores={})
    for stage in stages:
        path = folder / (stage + ".json")
        info = read(path)
        if (info["book"] != book or info["control"] != request["control"] or info["seeds"] != request["seeds"]
                or info["group_plies"] != 4):
            raise ValueError("Unmatched league results")
        expected_pairs = league.plan(list(expected), request["control"], stage, [], False)[stage]
        if not all(f"{a}-vs-{b}" in info["scores"] for a, b in expected_pairs):
            raise ValueError("Missing scheduled pairing")
        summary[stage] = digest(path)
        for key, outcome in info["scores"].items():
            item = metric(folder, key, outcome, request)
            if key in summary["scores"] or item["games"] != len(families) * 4:
                raise ValueError("Duplicate or incomplete game list")
            summary["scores"][key] = item
    return summary


def panels(root, player, reference, seeds):
    path = root / "report.json"
    record = read(path)
    identities = read(root / "inputs.json")
    if identities["protocol"] != record["protocol"] or record["protocol"]["device"] != "cpu":
        raise ValueError("Different development protocols")
    for role, by_seed in (("candidate", player), ("reference", reference)):
        ids = [stamp(read(by_seed[s].with_suffix(".json"))) for s in seeds]
        if (identities[role] != ids or [entry["metadata"] for entry in record["players"][role]] != ids
                or [entry["seed"] for entry in record["players"][role]] != seeds):
            raise ValueError(f"Wrong panel identity for {role}")
    return dict(receipt=digest(path), paired=record["paired"])


def assemble(work, arms, control, results, book, stages, panel_prefix=None):
    """Require complete matches for every requested stage. No selection by exception."""
    players, _, seeds = league.roster(read(arms), control)
    report = dict(role="development", control=control, seeds=seeds, players={})
    for name, rows in players.items():
        paths = [rows[seed].parent for seed in seeds]
        meta = read(paths[0] / "model.json")
        recipe = {k: meta[k] for k in league.RECIPE if k in meta and k != "shards"}
        arm = dict(recipe=recipe, fits=[checkpoint(p) for p in paths])
        if panel_prefix and name != control:
            folder = work / "v63/dev-results" / f"{panel_prefix}-{name}"
            arm["panels"] = panels(folder, rows, players[control], seeds)
        report["players"][name] = arm
    report.update(add_matches(work, report, results, book, stages))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "arms", "results", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--control", required=True)
    p.add_argument("--book", choices=("screen", "extra", "final"), required=True)
    p.add_argument("--stages", nargs="+", choices=("primary", "rivals", "stockfish", "pawn"),
                   default=["primary", "rivals", "stockfish"])
    p.add_argument("--panel-prefix")
    args = p.parse_args(argv)
    data = assemble(args.work.resolve(), args.arms, args.control, args.results, args.book,
                    args.stages, args.panel_prefix)
    save(args.out, data)
    print(len(data["players"]), "treatments", sum(d["games"] for d in data["scores"].values()), "games")


if __name__ == "__main__":
    main()
