r"""CPU regression checks on familiar development cases only.

    python -m benchmarks.evaluation.rev2_dev_checks --work ../work \
        --candidate a1 a2 --reference b1 b2 --cache ../work/dev-cache --out ../work/a-vs-b

Supply one or two matched pairs of completed model directories, in seed order.
Rerun with the same arguments to reuse completed panels. Use a new output
directory for another comparison. No opening books or qualification cases.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import chess
import chess.syzygy
import numpy as np

from benchmarks.data.rev2_cache import check, PROTECTED
from benchmarks.evaluation import conversion
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_comparison import check_match, paired
from gep.evaluation import puzzles


DEV = "v59/panel/dev.npz"
# rev2_bundle keeps x, aux, m, count and score byte-identical to the pinned V59 arrays.
SLIM_DEV = "f082dff870858b564cdd53be7e66ac6f217315214b42ab69d9f27ff9f0ba022f"
PUBLIC = "data/puzzles.csv"
STARTS = "v60/extra/starts.json"
TABLES = "v46/checksums.json"
SOURCES = {
    DEV: PROTECTED[DEV],
    PUBLIC: "099d54e681a07b9e82b4462aaf5436a6e833edc6f56b92ea7c2d2413f7efbe48",
    STARTS: "3ff43ecbee2901a74f276933c61b769f12e46344631f0068b6c17d9bccce9923",
    TABLES: "20d65ae36904b6fa2d42bf05d3b16918b69668efc484cdf22a53995b98f0e182",
}
RECIPE = ("size", "variant", "params", "passes", "positions", "steps", "batch", "optimizer",
          "precision", "mlx", "warmup", "blend", "teacher_adjustment", "teacher_export",
          "labels_sha256", "auxiliary", "auxiliary_weight", "arm", "parent", "forecast_sha256",
          "rate", "shards", "batching", "dev_sha256")


def matched(candidate, reference):
    if len(candidate) != len(reference) or len(candidate) not in (1, 2):
        raise ValueError("Supply one or two matched pairs")
    for group in (candidate, reference):
        for key in ("seed", "weights_sha256"):
            if len({r[key] for r in group}) != len(group):
                raise ValueError(f"Repeated {key}")
        if any(r.get(k) != group[0].get(k) for r in group for k in RECIPE):
            raise ValueError("Different recipes within an arm")
    for a, b in zip(candidate, reference):
        if a["inference"] != "rev2" or b["inference"] != "rev2":
            raise ValueError("Expected Rev 2 checkpoints")
        if bool(a.get("forecast_sha256")) != bool(b.get("forecast_sha256")):
            raise ValueError("Cannot pair a forecast update with a full fit")
        if a.get("forecast_sha256"):
            if any(a[k] != b[k] for k in ("size", "seed", "positions", "steps", "batch", "order",
                                          "parent", "optimizer", "rate", "precision", "mlx", "forecast_sha256")):
                raise ValueError("Unmatched forecast fits")
        else:
            if "curve" not in a or "curve" not in b:
                raise ValueError("Expected completed fits with training curves")
            check_match(a, b)
            if a["dev_sha256"] not in (SOURCES[DEV], SLIM_DEV):
                raise ValueError("Wrong ordinary development panel")


def endgames(player, starts, table):
    records = []
    summary = conversion.evaluate(player, starts, table, seed=6002, cap=1000, records=records)
    if summary["incomplete"] or [g["fen"] for g in records] != starts:
        raise ValueError("Incomplete or reordered endgames")
    wins, draws = [], []
    for g in records:
        victory = g["result"] == ("1-0" if chess.Board(g["fen"]).turn else "0-1")
        if g["wdl"] == 2:
            wins.append(victory)
        else:
            draws.append(victory or g["result"] == "1/2-1/2")
    if (sum(wins), sum(draws)) != (summary["wins_converted"], summary["draws_saved"]):
        raise ValueError("Inconsistent endgame counts")
    return summary, dict(wins=wins, draws=draws)


def panels(work):
    from benchmarks.selfplay.half_arena import choices
    from benchmarks.training.scale_screen import evaluate
    from gep.training.core import labeled

    for name, sha in SOURCES.items():
        check(work / name, sha)
    tables = work / "v46/tables"
    for name, sha in read(work / TABLES).items():
        check(tables / name, sha)
    dev = labeled(work / DEV)
    with np.load(work / DEV) as data:
        scores = data["score"]
    rows = puzzles.read_puzzles(work / PUBLIC)
    starts = read(work / STARTS)

    def ordinary(model):
        stats, raw = evaluate(model, dev, scores, 128)
        return dict(total=len(scores), **stats), dict(loss=raw["loss"].tolist(), hits=raw["hit"].tolist())

    def tactics(model):
        stats = puzzles.score(model, rows, return_solved=True)
        return stats, dict(puzzles=stats.pop("solved_flags"))

    def endings(model):
        def player(boards):
            for i in range(0, len(boards), 128):
                yield from choices(model, boards[i:i + 128])
        with chess.syzygy.open_tablebase(str(tables)) as table:
            return endgames(player, starts, table)

    return dict(ordinary=ordinary, puzzles=tactics, endgames=endings)


def stamp(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def score(folder, meta, checks, cache, protocol):
    from benchmarks.training.rev2 import load_model

    weights = check(folder / "model.safetensors", meta["weights_sha256"])
    if read(folder / "model.json") != meta:
        raise ValueError("Checkpoint metadata changed")
    identity = dict(protocol=stamp(protocol), metadata=stamp(meta), weights=meta["weights_sha256"])
    directory = cache / stamp(identity)
    directory.mkdir(parents=True, exist_ok=True)
    stats = {k: meta[k] for k in (*RECIPE, "seed", "train_s") if k in meta and k != "shards"}
    model, cases = None, {}
    for key, evaluate in checks.items():
        path = directory / (key + ".json")
        if not path.exists():
            if model is None:
                model = load_model(weights)
            start = monotonic()
            summary, values = evaluate(model)
            record = dict(identity=identity, panel=key, summary=summary, cases=values, seconds=monotonic() - start)
            try:
                save(path, dict(record=record, sha256=stamp(record)))
            except ValueError:
                # Another comparison may have timed this same reference concurrently.
                other = read(path)["record"]
                if dict(other, seconds=record["seconds"]) != record:
                    raise
        entry = read(path)
        row = entry["record"]
        if entry["sha256"] != stamp(row) or row["identity"] != identity or row["panel"] != key:
            raise ValueError("Changed cached panel")
        cases.update(row["cases"])
        stats[key] = dict(**row["summary"], seconds=row["seconds"], sha256=entry["sha256"])
        print(folder.name, key, round(row["seconds"], 2), "s", row["summary"], flush=True)
    return dict(**identity, **stats), cases


def run(work, candidate, reference, out, cache=None):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    groups = dict(candidate=candidate, reference=reference)
    metadata = {k: [read(d / "model.json") for d in paths] for k, paths in groups.items()}
    matched(**metadata)
    protocol = dict(sources=SOURCES, device="cpu", mlx=mx.__version__, chess=chess.__version__,
                    numpy=np.__version__, evaluator=digest(Path(__file__)),
                    policy="Greedy one-call policy with queen promotions. Syzygy replies in endgames only.",
                    scope="Development only. Paired case intervals conditional on fitted players.")
    out.mkdir(parents=True, exist_ok=True)
    save(out / "inputs.json", dict(protocol=protocol, **{k: list(map(stamp, v)) for k, v in metadata.items()}))
    checks = panels(work)
    players, arrays = {}, {}
    for arm, paths in groups.items():
        results = [score(d, m, checks, cache or out / "cache", protocol)
                   for d, m in zip(paths, metadata[arm], strict=True)]
        players[arm] = [stats for stats, _ in results]
        arrays[arm] = [values for _, values in results]
    changes = {key: paired([x[key] for x in arrays["candidate"]], [x[key] for x in arrays["reference"]])
               for key in ("loss", "hits", "puzzles", "wins", "draws")}
    report = dict(protocol=protocol, players=players, paired=changes)
    save(out / "report.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("candidate", "reference"):
        p.add_argument("--" + name, type=Path, nargs="+", required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    print(json.dumps(run(**vars(p.parse_args()))["paired"], indent=2))


if __name__ == "__main__":
    main()
