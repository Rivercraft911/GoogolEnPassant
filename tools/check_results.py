"""Check the arithmetic of the published Book results without the training environment."""
import json
from pathlib import Path

RECORD = Path(__file__).resolve().parents[1] / "benchmarks/results/v65.json"


def require(condition, group):
    if not condition:
        raise ValueError(f"Inconsistent result in {group}")


def check_match(label, row, starts):
    counts = [row[key] for key in ("wins", "draws", "losses", "incomplete")]
    require(all(type(n) is int and n >= 0 for n in counts), label)
    wins, draws, _, unfinished = counts
    games = sum(counts)
    require(games == 2 * starts == row.get("attempted", row.get("games")), label)
    require(row.get("completed", games - unfinished) == games - unfinished, label)
    points = wins + draws / 2
    bounds = [points / games, (points + unfinished) / games]
    require(bounds == row["observed_score_bounds"], label)
    if not unfinished and "score" in row:
        require(row["score"] == bounds[0], label)
    return games


def check(report):
    games = report["games"]
    total = 0
    for name, suite in games.items():
        if name == "stockfish":
            results = {nodes: pair["scores"]["180"] for nodes, pair in suite["results"].items()}
        else:
            results = suite["scores"]
        count = sum(check_match(f"{name}/{key}", row, suite["starts"])
                    for key, row in results.items())
        require(count == suite["attempted"], name)
        total += count
    require(total == report["new_games"], "game count")

    panel = report["panels"]
    groups = panel["puzzles"]["groups"]
    for key, row in groups.items():
        kept, lost, gained = (row[k] for k in ("retained", "lost", "gained"))
        require(0 <= kept + lost + gained <= row["n"] and min(kept, lost, gained) >= 0, key)
        require(abs((gained - lost) / row["n"] - row["change"]) < 1e-12, key)
    for field in ("retained", "lost", "gained", "n"):
        require(groups["all"][field] == groups["solved"][field] + groups["missed"][field], field)
    for budget, key in [("60", "lost"), ("180", "gained")]:
        count = panel["stats"][budget]["puzzles"]
        require(groups["all"]["retained"] + groups["all"][key] == count["count"], budget)
        require(count["n"] == groups["all"]["n"], budget)
    return total


if __name__ == "__main__":
    report = json.loads(RECORD.read_text(encoding="utf-8"))
    total = check(report)
    for key, label in [("direct", "Book 60M"), ("pawn", "Pawn"), ("l1", "L1-long")]:
        row = report["games"]["extra"]["scores"][key]
        print(f"Book 180M vs {label:8} {row['wins']} W / {row['draws']} D / "
              f"{row['losses']} L   {row['score']:.2%}")
    puzzles = report["panels"]["stats"]["180"]["puzzles"]
    print(f"{total:,} games accounted for. {puzzles['count']:,} of {puzzles['n']:,} puzzles solved.")
