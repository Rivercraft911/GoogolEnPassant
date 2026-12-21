"""Evaluate the single 180M Book on local development games and public panels."""

import argparse
from pathlib import Path

import mlx.core as mx

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v65_games as games, v65_panels as panels
from benchmarks.training import v65_book as book


def stage_counts():
    return {**{k: games.count(k) for k in games.SIZES},
            "stockfish": 2 * games.SIZES["extra"][0] * len(games.engine.BUDGETS)}


def preflight(work, control, suites):
    """Verify the reference summaries before the student exists. Never play a game here."""
    expected = stage_counts()
    if (sum(expected.values()) != 5888 or set(suites) != set(games.SIZES)
            or games.PROTOCOL["bootstrap_replicates"] != 20_000 or games.PROTOCOL["cap"] != 320):
        raise ValueError("Different evaluation design")
    panels.anchors(work, panels.v64_panels.cpu_protocol(), control)
    panels.cases.panels(work)
    for name in games.OPPONENTS:
        path, stamp = games.RIVALS[name]
        check(work / path, stamp)
    for suite in suites.values():
        for name, row in suite.scores.items():
            folder = suite.control / f"60m-vs-{name}"
            check(folder / "summary.json", row["receipt"])
            report = read(folder / "pooled/summary.json")
            if games.dev.summarize(report, control, games.RIVALS[name][1], suite.families) != row:
                raise ValueError("Control disagrees with saved scores")
    _, prior = games.engine_inputs(work, suites["extra"])
    for n in games.engine.BUDGETS:
        folder = work / f"v64/engine-eval/{book.SEED}/60-vs-{n}"
        old = prior["results"][str(n)]
        row = read(check(folder / "summary.json", old["scores"]["60"]["receipt"]))
        games.engine.verify(row, prior["players"]["60"], old["engine"], suites["extra"].sha, 320)
    frozen = games.reference("refit-60m")
    if frozen["observed"]["60"]["weights"] != control.row["weights_sha256"]:
        raise ValueError("Different forecast anchor")
    return expected


def costs(work, fit):
    info = read(work / "v65/inputs/completed.json")
    done = read(fit.weights.parent / "completed.json")
    timing = dict(labels=info["new_labels"], teacher_s=info["new_teacher_s"],
                  label_preparation_s=info["new_preparation_s"], bytes_added=info["new_bytes"],
                  audited=info["checked"], max_error=info["max_error"], prefix=book.SHARED * book.BLOCK,
                  trained=done["new_visits"], train_s=done["train_s"], full_train_s=fit.row["train_s"],
                  updates=fit.row["steps"], input_receipt=digest(work / "v65/inputs/completed.json"))
    if (timing["labels"] != 120_000_000 or timing["trained"] != 135_000_000
            or timing["trained"] + timing["prefix"] != book.TARGET or timing["updates"] != 351720
            or timing["teacher_s"] > timing["label_preparation_s"]):
        raise ValueError("Inconsistent training budget")
    return timing


def run(work, *, execute=False, verify=False, only=()):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    folder = work / "v65/evaluation"

    def stop():
        games.dev.guard(work)
        book.inputs.guard(work, folder)

    stop()
    if not (execute or verify):
        player = book.parent(work)
        return preflight(work, player, games.suites(work, player))

    fits = book.finished(work, stop)
    if games.pair(fits) != (60, 180):
        raise ValueError("Expected the finished 60M and 180M Book endpoints")
    suites = games.suites(work, fits[60])
    expected = preflight(work, fits[60], suites)
    stages = ["extra", "panels", "original", *games.openings.FAMILIES, "stockfish"]
    if set(only) - set(stages) or (only and not execute):
        raise ValueError("Unknown stage or partial verification")
    folder.mkdir(parents=True, exist_ok=True)
    evidence = {}
    for name in stages:
        if only and name not in only:
            continue
        stop()
        print("Checking" if verify else "Evaluating", name, flush=True)
        if name == "panels":
            row = panels.evaluate(work, folder, fits, stop)
        elif name == "stockfish":
            row = games.stockfish(work, folder, fits, suites["extra"], stop, execute=execute)
        else:
            row = games.compare(work, folder, fits, suites[name], stop, execute=execute)
        path = folder / f"{name}.json"
        if execute:
            save(path, row)
        if read(path) != row or (name != "panels" and row["attempted"] != expected[name]):
            raise ValueError(f"Different {name} results or count")
        evidence[name] = row
        print(name, digest(path), flush=True)
    if only:
        return list(evidence)
    stop()
    grades = evidence.pop("panels")
    data = dict(role="development", seed=book.SEED, params=book.scale.WEIGHTS, device="cpu",
                mlx=mx.__version__, selection=book.scale.INDEX, sources=games.SOURCES,
                code={Path(m).name: digest(Path(m)) for m in (__file__, games.__file__, panels.__file__)},
                fits={str(m): f.identity() for m, f in fits.items()}, costs=costs(work, fits[180]),
                primary="extra/direct", new_games=sum(expected.values()), games=evidence, panels=grades,
                forecasts=panels.forecasts(grades, evidence["original"]))
    dest = folder / f"book-{book.SEED}-180m.json"
    if execute:
        save(dest, data)
    if read(dest) != data:
        raise ValueError("Published results changed")
    return dict(file=dest.name, sha256=digest(dest), games=data["new_games"],
                primary=evidence["extra"]["scores"]["direct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Play missing games and publish receipts")
    mode.add_argument("--verify", action="store_true", help="Replay and check an existing full report")
    parser.add_argument("--only", nargs="+", choices=[*stage_counts(), "panels"],
                        help="Run these parts only. Omit to finish and verify the entire set.")
    args = parser.parse_args()
    if args.only and not args.execute:
        parser.error("--only requires --execute")
    print(run(args.work.resolve(), execute=args.execute, verify=args.verify, only=args.only or ()), flush=True)
