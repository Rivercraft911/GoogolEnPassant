"""Measure the effect of changing the Book checkpoint after move 30."""

import argparse
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as games, v64_endpoints as dev
from benchmarks.evaluation.rev2_league import RIVALS, opening_book
from benchmarks.reporting import v64_extra as extra
from benchmarks.reporting.v64_endpoints import RESULTS
from benchmarks.reporting.v64_suites import SEED
from benchmarks.training.rev2_study import opening_scores


PLY = 60
# Row order AA, AB, BA, BB. A is the earlier checkpoint.
CONTRASTS = {
    "total": (-1, 0, 0, 1),
    "earlier": (-.5, -.5, .5, .5),
    "later": (-.5, .5, -.5, .5),
    "earlier_minus_later": (0, -1, 1, 0),
    "earlier_fixed_A_finish": (-1, 0, 1, 0),
    "earlier_fixed_B_finish": (0, -1, 0, 1),
    "later_fixed_A_prefix": (-1, 1, 0, 0),
    "later_fixed_B_prefix": (0, 0, -1, 1),
}


def switched(early, late, stop):
    """All starts are 14 plies, so every surviving board moves at the same ply."""
    def choose(boards):
        stop()
        plies = {board.ply() for board in boards}
        if len(plies) != 1:
            raise ValueError("Expected a synchronous batch of full histories")
        player = early if plies.pop() < PLY else late
        return player(boards)
    return choose


def continuations(first, second):
    """Upgrade only the continuation. Include the opponent's move 31 for Black."""
    row = dict(games=len(first), reached=0, changed=0, better=0, worse=0, unchanged=0, incomplete=0)
    for a, b in zip(first, second, strict=True):
        white = a["candidate_white"]
        offset = PLY + int(not white)
        if (any(a[k] != b[k] for k in ("opening", "opening_plies", "candidate_white"))
                or a["line"][:offset] != b["line"][:offset]
                or (min(len(a["line"]), len(b["line"])) <= offset and a != b)):
            raise ValueError("The two games differ before the first possible handoff")
        row["reached"] += int(len(a["line"]) > offset)
        row["changed"] += int(a["line"] != b["line"])
        if "*" in (a["result"], b["result"]):
            row["incomplete"] += 1
            continue
        points = {"1-0": int(white), "0-1": int(not white), "1/2-1/2": .5}
        delta = points[b["result"]] - points[a["result"]]
        row["better" if delta > 0 else "worse" if delta < 0 else "unchanged"] += 1
    return row


def contrast(bounds, coefficients):
    """Use each game's worst or best score according to the sign of its coefficient."""
    a = np.asarray(bounds)
    if (a.ndim != 3 or a.shape[0] != 4 or a.shape[-1] != 2 or len(coefficients) != 4
            or not np.all((0 <= a) & (a <= 1)) or np.any(a[..., 0] > a[..., 1])):
        raise ValueError("Expected four sets of aligned opening bounds")
    return sum(c * (x if c >= 0 else x[:, ::-1]) for c, x in zip(coefficients, a, strict=True))


def effects(paired, families):
    changes = {}
    arrays = [paired[name] for name in ("AA", "AB", "BA", "BB")]
    for name, coefficients in CONTRASTS.items():
        rows = contrast(arrays, coefficients)
        interval = games.grouped_interval(rows, families)
        changes[name] = dict(bounds=rows.mean(axis=0).tolist(), interval=interval["paired_bootstrap_95pct"])
    return changes


def compare(work, root, marks, fits, data, lines, families, rival, execute, stop):
    import mlx.core as mx

    opponent, sha = RIVALS[rival]
    other, info = games.load(check(work/opponent, sha))
    players, history, paired, scores = {}, {}, {}, {}
    controls = work/"v64/extra-eval/matches"/str(SEED)
    protocol = dict(opponent=info, openings_sha256=data["games"]["openings"], cap=dev.CAP,
                    device="cpu", mlx=mx.__version__, python_chess=chess.__version__,
                    block_size=games.BLOCK, rules=dev.RULES)

    def collect(name, path, manifest, play=None):
        stop()
        rows, receipt = games.blocks(path, lines, manifest, players=play)
        history[name] = rows
        paired[name], = opening_scores([path], {"by_run": [receipt]})
        scores[name] = {k: receipt[k] for k in ("games", "wins", "draws", "losses", "incomplete",
                                                "observed_score_bounds")}
        scores[name]["receipt"] = games.digest(path/"summary.json")
        print(rival, name, scores[name]["observed_score_bounds"], flush=True)

    for symbol, m in marks.items():
        path = controls/f"{m}m-vs-{rival}"
        players[symbol], identity = games.load(fits[m].weights)
        manifest = games.read(path/"manifest.json")
        expected = data["games"]["scores"][str(m)][rival]
        check(path/"summary.json", expected["receipt"])
        if manifest != dict(candidate=identity, **protocol):
            raise ValueError("Original game used different players or rules")
        collect(symbol*2, path, manifest)
        if any(scores[symbol*2][k] != expected[k] for k in scores[symbol*2] if k != "games"):
            raise ValueError("Unmatched original match scores")

    for left, right in ("AB", "BA"):
        path = root/f"{marks[left]}m-{marks[right]}m-vs-{rival}"
        candidate = dict(switch_ply=PLY, before=fits[marks[left]].identity(), after=fits[marks[right]].identity(),
                         original=scores[left*2]["receipt"])
        manifest = dict(candidate=candidate, **protocol)
        if execute:
            path.mkdir(parents=True, exist_ok=True)
            games.save(path/"manifest.json", manifest)
        if games.read(path/"manifest.json") != manifest:
            raise ValueError("Different handoff or players")
        play = (switched(players[left], players[right], stop), other) if execute else None
        collect(left+right, path, manifest, play)
    prefixes = {p: continuations(history[p+"A"], history[p+"B"]) for p in ("A", "B")}
    return dict(scores=scores, continuations=prefixes, effects=effects(paired, families))


def run(work, through, *, execute=False):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work/"v64/switch"/str(SEED)

    def stop():
        dev.guard(work)
        if (root/"STOP").exists():
            raise SystemExit("Stop requested")

    stop()
    fits, sources, excluded, original = extra.cohort(work, through)
    marks = dict(A=10 if through == 30 else 30, B=through)
    path, sha, families = opening_book(work, "extra")
    lines = games.book(check(path, sha))
    extra.verify_book(lines, families, original)
    name = f"book-{SEED}-extra-{through}m.json"
    source = check(work/"v64/extra-eval"/name, games.digest(RESULTS/f"v64-extra-{through}m.json"))
    data = games.read(source)
    if (data["through"] != through or data["seed"] != SEED or data["role"] != "development"
            or data["fits"] != {str(m): f.identity() for m, f in fits.items()}
            or data["games"]["openings"] != sha or excluded["v63/extra/book.json"] != sha
            or not sources.items() <= data["sources"].items()):
        raise ValueError("Different controls or opening suite")
    results = {r: compare(work, root, marks, fits, data, lines, families, r, execute, stop)
               for r in ("l1", "pawn")}
    stop()
    return dict(role="development", seed=SEED, through=through, marks=marks, after_plies=PLY,
                source=games.digest(source), params=982_214, families=len(families), openings=sha,
                bootstrap_seed=games.SEED, bootstrap_replicates=games.DRAWS, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--through", type=int, choices=(30, 60), required=True)
    parser.add_argument("--execute", action="store_true", help="Play missing games on CPU")
    args = parser.parse_args()
    work = args.work.resolve()
    report = run(work, args.through, execute=args.execute)
    out = work/f"v64/switch/{SEED}/book-{SEED}-switch-{args.through}m.json"
    games.save(out, report)
    print(out, games.digest(out))


if __name__ == "__main__":
    main()
