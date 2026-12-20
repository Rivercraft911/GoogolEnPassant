"""Replay the measured Book games and split them by the original development opening labels."""

import argparse
from collections import Counter
from pathlib import Path

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_families import COUNTS
from benchmarks.evaluation import rev2_matches as games, v64_endpoints as dev
from benchmarks.evaluation.rev2_league import OPENINGS, RIVALS, opening_book
from benchmarks.reporting.rev2_endpoint_games import paired_change
from benchmarks.training.rev2_study import opening_scores


SEED = 6411
SUITES = ("realistic", "balanced", "chaotic")


def subsets(labels, families, counts=COUNTS):
    if (len(labels) != len(families) or Counter(labels) != counts or set(counts) != set(SUITES)
            or min(counts.values()) <= 0):
        raise ValueError("Unexpected development opening mix")
    return {name: [i for i, label in enumerate(labels) if label == name] for name in SUITES}


def scores(rows, ids, families):
    """Keep both colors and retain incomplete games as bounds, including within small suites."""
    if len(rows) != 2*len(families) or not ids or len(ids) != len(set(ids)):
        raise ValueError("Incomplete or duplicate start")
    selected = []
    for i in ids:
        if not 0 <= i < len(families):
            raise ValueError("Unknown start")
        for color in (0, 1):
            row = rows[2*i+color]
            if row["opening"] != i or row["candidate_white"] is not (color == 0):
                raise ValueError("Mismatched history or colors")
            selected.append(row)
    result = games.summarize([selected], families=[families[i] for i in ids])
    return {k: result[k] for k in ("games", "wins", "draws", "losses", "incomplete",
                                   "observed_score_bounds", "grouped")}


def run(work, through):
    root = work/"v64/scale-eval"
    source = root/f"book-{SEED}-{through}m.json"
    data = games.read(source)
    marks = [m for m in (10, 30, 60) if m <= through]
    dev.guard(work)
    starts, sha, families = opening_book(work, "final")
    lines = games.book(check(starts, sha))
    manifest = games.read(check(starts.parent/"manifest.json", OPENINGS))["books"]["final"]
    groups = subsets(manifest["categories"], families)
    results = data["games"]
    if (through != marks[-1] or data["role"] != "development" or data["seed"] != SEED
            or data["millions"] != through or data["selection"] != dev.SELECTION
            or results["openings"] != sha or results["families"] != 50 or results["group_plies"] != 4
            or set(results["scores"]) != set(map(str, marks))
            or set(results["direct"]) != {f"{through}m-{m}m" for m in marks[:-1]}):
        raise ValueError("Different Book study or opening histories")
    output = {s: dict(starts=len(ids), families=len({families[i] for i in ids}),
                      scores={}, direct={}, changes={}) for s, ids in groups.items()}
    records = {}

    def load(mark, rival, row, opponent):
        dev.guard(work)
        name = f"{mark}m-vs-{rival}"
        folder = root/"matches"/str(SEED)/name
        check(folder/"summary.json", row["receipt"])
        history, receipt = games.blocks(folder, lines, games.read(folder/"manifest.json"))
        if (receipt["candidate"]["weights_sha256"] != data["fits"][str(mark)]["weights"]
                or receipt["opponent"]["weights_sha256"] != opponent or receipt["openings_sha256"] != sha
                or receipt["cap"] != dev.CAP or receipt["rules"] != dev.RULES or receipt["device"] != "cpu"
                or any(receipt[k] != row[k] for k in ("wins", "draws", "losses", "incomplete",
                                                       "observed_score_bounds"))):
            raise ValueError("Unexpected player, rules or result")
        records[name] = row["receipt"]
        return history, opening_scores([folder], {"by_run": [receipt]})

    paired = {}
    for m in marks:
        for rival in ("l1", "pawn"):
            history, paired[m, rival] = load(m, rival, results["scores"][str(m)][rival], RIVALS[rival][1])
            for s, ids in groups.items():
                output[s]["scores"].setdefault(str(m), {})[rival] = scores(history, ids, families)
    for m in marks[:-1]:
        key = f"{through}m-{m}m"
        history, _ = load(through, f"book-{m}m", results["direct"][key], data["fits"][str(m)]["weights"])
        for s, ids in groups.items():
            output[s]["direct"][key] = scores(history, ids, families)
            output[s]["changes"][key] = {
                r: paired_change(paired[through, r][:, ids], paired[m, r][:, ids], [families[i] for i in ids])
                for r in ("l1", "pawn")}
    return dict(role="development", seed=SEED, through=through, source=games.digest(source),
                book=sha, labels=OPENINGS, receipts=records, group_plies=4,
                draws=games.DRAWS, bootstrap_seed=games.SEED, suites=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--through", required=True, type=int, choices=(30, 60))
    args = parser.parse_args()
    work = args.work.resolve()
    report = run(work, args.through)
    out = work/f"v64/scale-eval/book-{SEED}-suites-{args.through}m.json"
    games.save(out, report)
    print(out, games.digest(out))


if __name__ == "__main__":
    main()
