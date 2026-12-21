"""Pair finished 180M and 60M Book on the fixed V64 development openings."""

from dataclasses import dataclass
from pathlib import Path

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as arena, v64_endpoints as dev
from benchmarks.evaluation.rev2_league import RIVALS, opening_book
from benchmarks.evaluation.rev2_matches import digest, read
from benchmarks.reporting import v64_extra as extra, v64_openings as openings, v64_stockfish as engine
from benchmarks.reporting.rev2_endpoint_games import paired_change
from benchmarks.training import v65_book as book
from benchmarks.training.rev2_study import opening_scores


RESULTS = book.inputs.RESULTS
SEED = book.SEED
OPPONENTS = ("l1", "pawn")
SIZES = dict(extra=(320, 320), original=(96, 50),
             **{k: (128, n) for k, n in openings.FAMILIES.items()})
PROTOCOL = dict(group_plies=4, cap=dev.CAP, bootstrap_seed=arena.SEED, bootstrap_replicates=arena.DRAWS)
SOURCES = {
    "extra-60m": "d20a23576d9a97af269dbd1cb8b7d716b9c5acf90b759d707e6e6ed9f64d0dda",
    "openings-60m": "12fecb2920694b990a03a008f55e65a0985c6d229c6e1071c42e5e1d8fdc65f1",
    "stockfish-60m": "82a6003cf2f3cdec5e420ca25fb36ca10f52c3fac5ca61dfc84626ab035cea47",
    "refit-60m": "7957e1ae0282f8b2eb19efa4da18550d1fb3d59d4642a649c0ced7231cc6ff0d",
    "recovery": "64f61b0f19d71f25041b048246f5d327fa13dc3faf17363ffadb38142a1cbcfa",
}


def reference(name):
    data = read(check(RESULTS / f"v64-{name}.json", SOURCES[name]))
    if data["seed"] != SEED or data["role"] != "development":
        raise ValueError("Different run or evaluation split")
    return data


def laws():
    inventory = read(check(RESULTS / "v64-ready.json", book.inputs.INVENTORY))
    return read(check(RESULTS / "v64-laws.json", inventory["results"]))


@dataclass(frozen=True)
class Suite:
    name: str
    path: Path
    sha: str
    families: list
    control: Path
    scores: dict

    def identity(self):
        return dict(openings=self.sha, starts=len(self.families), families=len(set(self.families)), **PROTOCOL)


def suites(work, control):
    """Recheck the exclusion list, original opening lines and four-ply family counts."""
    fits, source, excluded, initial = extra.cohort(work, 60)
    policy, groups = reference("extra-60m"), reference("openings-60m")
    scale = work / "v64/scale-eval"
    stamp = laws()["receipts"]["60m"]
    main = read(check(scale / f"book-{SEED}-60m.json", stamp))
    if (source["main"] != stamp or fits[60].identity() != control.identity()
            or any(report["fits"]["60"] != control.identity() for report in (policy, groups))):
        raise ValueError("Wrong 60M player or original results")
    data = {}

    def register(name, panel, base, past):
        path, sha, families = panel
        row = Suite(name, path, sha, families, base / "matches" / str(SEED), past["scores"]["60"])
        if (sha != excluded[str(path.relative_to(work))] or SIZES[name] != (len(families), len(set(families)))
                or not row.identity().items() <= past.items() or set(row.scores) != set(OPPONENTS)):
            raise ValueError("Different development starts or reference settings")
        data[name] = row

    policy_book = opening_book(work, "extra")
    extra.verify_book(arena.book(check(*policy_book[:2])), policy_book[2], initial)
    register("extra", policy_book, work / "v64/extra-eval", policy["games"])
    register("original", opening_book(work, "final"), scale, main["games"])
    for name, panel in openings.panels(work, excluded, initial).items():
        register(name, panel, work / "v64/opening-eval" / name, groups["suites"][name])
    if set(data) != set(SIZES):
        raise ValueError("Missing development suite")
    return data


def count(name):
    """New games only. The original 96 starts check the two opponent forecasts."""
    return 2 * SIZES[name][0] * (len(OPPONENTS) + int(name != "original"))


def pair(fits):
    a, b = sorted(fits)
    if (any(m != player.millions or player.seed != SEED for m, player in fits.items())
            or fits[a].row["weights_sha256"] == fits[b].row["weights_sha256"]):
        raise ValueError("Expected two distinct finished players at their stated budgets")
    return a, b


def compare(work, root, fits, suite, stop, *, execute):
    """Play the direct match first. Replay prior control histories for paired changes."""
    before_mark, after_mark = pair(fits)
    control, student = fits[before_mark], fits[after_mark]
    folder = root / suite.name

    def verify(dest, first, opponent):
        stop()
        if first is student and execute:
            path = opponent.weights if isinstance(opponent, dev.Fit) else check(work / opponent[0], opponent[1])
            dev.play(first.weights, path, check(suite.path, suite.sha), dest, stop)
        expected = opponent if isinstance(opponent, dev.Fit) else opponent[1]
        score, values = dev.verify(dest, check(suite.path, suite.sha), folder / "pooled" / dest.name,
                                   first, expected, suite.families, stop)
        if first is student:
            print(suite.name, dest.name, score["observed_score_bounds"], score["grouped"], flush=True)
        return score, values

    scores, changes = {}, {}
    if suite.name != "original":
        scores["direct"], _ = verify(folder / f"{after_mark}m-vs-book-{before_mark}m", student, control)
    for name in OPPONENTS:
        before, early = verify(suite.control / f"{before_mark}m-vs-{name}", control, RIVALS[name])
        if before != suite.scores[name]:
            raise ValueError(f"Different control score against {name}")
        scores[name], late = verify(folder / f"{after_mark}m-vs-{name}", student, RIVALS[name])
        changes[name] = paired_change(late, early, suite.families)
    attempted = sum(row["attempted"] for row in scores.values())
    if attempted != count(suite.name):
        raise ValueError("Missing match")
    return dict(**suite.identity(), attempted=attempted, scores=scores, control=suite.scores, changes=changes)


def engine_inputs(work, suite):
    prior = reference("stockfish-60m")
    protocol = read(check(RESULTS / "v63-secondary-book.json", engine.REFERENCE))["transfer"]
    path, stamp = RIVALS["stockfish64"]
    if (suite.name != "extra" or not suite.identity().items() <= prior.items()
            or prior["protocol"] != engine.REFERENCE):
        raise ValueError("Different Stockfish openings or rules")
    for n in engine.BUDGETS:
        expected = protocol[f"stockfish-{n}"]["opponent"]
        if (expected["binary_sha256"] != stamp or expected["nodes"] != n
                or prior["results"][str(n)]["engine"] != expected):
            raise ValueError("Different opponent or search budget")
    return check(work / path, stamp), prior


def stockfish(work, root, fits, suite, stop, *, execute):
    """Only Stockfish searches. Preserve the bounds for every capped game."""
    binary, prior = engine_inputs(work, suite)
    a, b = pair(fits)
    folder = root / "stockfish"
    identities = {m: arena.load(f.weights)[1] for m, f in fits.items()}
    if identities[a] != prior["players"][str(a)]:
        raise ValueError("Wrong control player")
    results = {}
    for n in engine.BUDGETS:
        old = prior["results"][str(n)]
        scores, arrays = {}, {}
        for mark, fit in fits.items():
            stop()
            base = work / "v64/engine-eval" / str(SEED) if mark == a else folder
            dest = base / f"{mark}-vs-{n}"
            path = check(suite.path, suite.sha)
            if mark == b and execute and not (dest / "summary.json").exists():
                arena.stockfish(fit.weights, binary, path, dest, nodes=n, cap=dev.CAP, check=stop)
            report = arena.aggregate([dest], path, folder / "pooled" / dest.name, group_plies=4)
            row, = report["by_run"]
            engine.verify(row, identities[mark], old["engine"], suite.sha, len(suite.families))
            if report["grouped"]["families"] != 320 or report["grouped"]["largest"] != 1:
                raise ValueError("Different Stockfish opening groups")
            arrays[mark] = opening_scores([dest], report)
            scores[str(mark)] = dict(receipt=row["summary_sha256"], **{k: report[k] for k in (
                "games", "wins", "draws", "losses", "incomplete", "observed_score_bounds", "grouped")})
            if mark == a and scores[str(a)] != old["scores"][str(a)]:
                raise ValueError("Stockfish control changed")
            print(mark, n, "nodes", report["observed_score_bounds"], flush=True)
        results[str(n)] = dict(engine=old["engine"], scores=scores,
                               change=paired_change(arrays[b], arrays[a], suite.families))
    return dict(**suite.identity(), protocol=engine.REFERENCE, results=results,
                attempted=sum(r["scores"][str(b)]["games"] for r in results.values()))
