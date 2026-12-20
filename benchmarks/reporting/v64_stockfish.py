"""Compare search-free players against the same two Stockfish budgets on development starts."""

import argparse
from pathlib import Path

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as games, v64_endpoints as dev
from benchmarks.evaluation.rev2_league import RIVALS, opening_book
from benchmarks.reporting import v64_extra as extra
from benchmarks.reporting.rev2_endpoint_games import paired_change
from benchmarks.reporting.rev2_secondary import ENGINE_RULES
from benchmarks.reporting.v64_endpoints import RESULTS
from benchmarks.reporting.v64_suites import SEED
from benchmarks.training.rev2_study import opening_scores


REFERENCE = "b9943bc7d2f51febb523b3ab5a2ec36a90d398650fd4f23081e51e2ac5faa150"
BUDGETS = (1024, 64)


def verify(row, player, engine, sha, size):
    if (row["candidate"] != player or row["opponent"] != engine
            or row["openings_sha256"] != sha or row["cap"] != dev.CAP
            or row["rules"] != ENGINE_RULES or row["block_size"] != games.BLOCK
            or row["device"] != "cpu" or row["games"] != 2*size
            or sum(row[k] for k in ("wins", "draws", "losses", "incomplete")) != 2*size):
        raise ValueError("Unexpected Stockfish protocol, player or game count")


def compare(arrays, marks, families):
    """Positive changes favor the named Book over the reference against a fixed opponent."""
    changes = {}
    for i, m in enumerate(marks):
        for earlier in [*marks[:i], "pawn", "l1"]:
            changes[f"{m}-{earlier}"] = paired_change(arrays[m], arrays[earlier], families)
    return changes


def run(work, through, *, execute=False):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work/"v64/engine-eval"

    def stop():
        dev.guard(work)
        if (root/"STOP").exists():
            raise SystemExit("Stop requested")

    stop()
    fits, sources, excluded, original = extra.cohort(work, through)
    path, sha, families = opening_book(work, "extra")
    extra.verify_book(games.book(check(path, sha)), families, original)
    if sha != excluded["v63/extra/book.json"]:
        raise ValueError("Openings differ from training exclusions")
    reference = games.read(check(RESULTS/"v63-secondary-book.json", REFERENCE))["transfer"]
    engine, stamp = RIVALS["stockfish64"]
    binary = check(work/engine, stamp)
    marks = [str(m) for m in sorted(fits)]
    players = {str(m): f.weights for m, f in fits.items()}
    players.update({name: check(work/RIVALS[name][0], RIVALS[name][1]) for name in ("l1", "pawn")})
    identities = {name: games.load(weights)[1] for name, weights in players.items()}
    if any(identities[name] != reference[name]["opponent"] for name in ("l1", "pawn")):
        raise ValueError("Different reference players")

    results = {}
    for n in BUDGETS:
        expected = reference[f"stockfish-{n}"]["opponent"]
        if (expected["binary_sha256"], expected["nodes"]) != (stamp, n):
            raise ValueError("Different engine or node count")
        arrays, scores = {}, {}
        for name, weights in players.items():
            stop()
            folder = root/str(SEED)/f"{name}-vs-{n}"
            print(folder.name, flush=True)
            if execute and not (folder/"summary.json").is_file():
                games.stockfish(weights, binary, path, folder, nodes=n, cap=dev.CAP, check=stop)
            report = games.aggregate([folder], check(path, sha), folder/"pooled", group_plies=4)
            row, = report["by_run"]
            verify(row, identities[name], expected, sha, len(families))
            if report["grouped"]["families"] != 320 or report["grouped"]["largest"] != 1:
                raise ValueError("Wrong opening groups")
            arrays[name] = opening_scores([folder], report)
            scores[name] = dict(receipt=row["summary_sha256"], **{k: report[k] for k in (
                "games", "wins", "draws", "losses", "incomplete", "observed_score_bounds", "grouped")})
            print(name, n, scores[name]["observed_score_bounds"], flush=True)
        results[str(n)] = dict(engine=expected, scores=scores, changes=compare(arrays, marks, families))
    if through == 60:
        prior = check(root/f"book-{SEED}-stockfish-30m.json", games.digest(RESULTS/"v64-stockfish-30m.json"))
        old = games.read(prior)
        for n, group in old["results"].items():
            for key in ("scores", "changes"):
                if any(results[n][key][k] != v for k, v in group[key].items()):
                    raise ValueError("Earlier Stockfish results changed")
        sources["earlier"] = games.digest(prior)
    stop()
    return dict(role="development", through=through, seed=SEED, sources=sources, protocol=REFERENCE,
                players=identities, starts=320, families=320, openings=sha, cap=dev.CAP, group_plies=4,
                bootstrap_seed=games.SEED, bootstrap_replicates=games.DRAWS, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--through", type=int, choices=(30, 60), required=True)
    parser.add_argument("--execute", action="store_true", help="Play missing games locally on CPU")
    args = parser.parse_args()
    work = args.work.resolve()
    result = run(work, args.through, execute=args.execute)
    out = work/f"v64/engine-eval/book-{SEED}-stockfish-{args.through}m.json"
    games.save(out, result)
    print(out, games.digest(out))


if __name__ == "__main__":
    main()
