"""After freeze, run one CPU stage of the independent 'Question the teacher' study."""
import argparse
import hashlib
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_sprint import SUITES
from benchmarks.data.rev2_suites import COUNT, key_at
from benchmarks.evaluation import rev2_matches as matches
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_gate as gate
from benchmarks.selfplay import rev2_question as q
from benchmarks.training.rev2_confirm import trainer_lock


SEEDS = (6241, 6242)
BOOKS = ("realistic", "balanced", "chaotic")
RELEASES = dict(book="c6f2511e1e8b0c2a0b5957910d1007267db784fe65aa00534f59460efce30a0b",
                blunder=q.RELEASE)
STAGES = ("select", "play", "verify", "pack", "fit", "matches", "grade")


def frozen(work, contract, stamp, *, complete=False):
    """Check the actual nominee, including its BT4 manifest or L1 origin, without opening a book."""
    root = work / "v61"
    spec = gate.contract_data(contract, stamp)
    if "backends" not in spec or spec["releases"] != RELEASES or not spec["candidate"]["blend"]:
        raise ValueError("Expected a frozen distillation recipe and the two V1 releases")
    _, _, shards, dev = gate.inputs(root, spec, "blunder", verify_book=False)
    origin = gate.locked_teacher(spec, shards)
    reserved = root / "data/challenge"
    source = read(check(reserved / "manifest.json", q.SOURCE))
    masks = read(check(reserved / "input.json", source["input"]))["excluded"]
    if any(masks[f"openings/{name}.json"] != sha for name, sha in spec["openings"].items()):
        raise ValueError("The reserved games were screened against different confirmation books")
    parent = root / "runs/confirm/blunder-candidate-6211/model.safetensors"
    meta = read(parent.with_suffix(".json"))
    gate.check_fit(spec, parent.parent, meta, "blunder", 6211, "candidate", shards, dev, origin,
                   complete=complete)
    check(parent, meta["weights_sha256"])
    teacher = check(work / "v23/kilroy/weights.safetensors", matches.L1)
    rivals = {k: check(work.parent / f"releases/v1.0.0/{k}.safetensors", h) for k, h in RELEASES.items()}
    design = dict(contract=stamp, origin="bt4" if origin else "l1", origin_sha256=spec["teacher_sha256"],
                  parent=digest(parent.with_suffix(".json")), student_sha256=meta["weights_sha256"],
                  teacher_sha256=matches.L1, releases=RELEASES, rivals=list(q.pairs.RIVALS),
                  pool=q.SOURCE, selection=q.SELECT, draws=list(q.DRAWS), temperature=.65,
                  cap=q.pairs.CAP, block=q.BLOCK, chess=chess.__version__, numpy=np.__version__,
                  engine=digest(Path(q.pairs.__file__)), protocol=digest(Path(q.__file__)))
    return parent, teacher, rivals, design


def select(work, out, parent, teacher, design, guard):
    games, deny, hits, info = q.reserve(work, guard)
    cases, counts = q.choose(games, deny, hits, matches.load(parent)[0], matches.load(teacher)[0], guard)
    save(out / "cases.json", cases)
    blocked = q.publish(out / "blocked.npz", keys=np.frombuffer(b"".join(sorted(deny)), dtype="V64"))
    save(out / "selection.json", dict(design=design, masks=info, counts=counts,
                                       cases=digest(out / "cases.json"), blocked=blocked))
    print(design["origin"], counts)


def updates(folder, parent, source, mlx):
    """Reconstruct and verify the exact paired shuffles and all six fit identities."""
    from benchmarks.training.rev2_challenge import ARMS, BATCH, RATE

    meta = read(parent.with_suffix(".json"))
    n = source["retained"]
    result = {}
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(n).astype(np.int32)
        for arm in ARMS:
            path = folder / f"blunder-{arm}-{seed}/model.safetensors"
            row = read(path.with_suffix(".json"))
            expected = {k: meta[k] for k in ("inference", "size", "variant", "passes", "params")}
            expected.update(arm=arm, seed=seed, parent_sha256=meta["weights_sha256"], proposal_sha256=matches.L1,
                            train_sha256=source["sha256"], positions=n, batch=BATCH, rate=RATE,
                            optimizer="adam", precision="fp32", steps=(n + BATCH - 1) // BATCH,
                            mlx=mlx, order=hashlib.sha256(order.tobytes()).hexdigest())
            if any(row.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Unmatched update {path}")
            result[arm, seed] = check(path, row["weights_sha256"])
    return result


def matchups(models, parent, teacher):
    from benchmarks.training.rev2_challenge import ARMS

    yield "parent_l1", [(parent, teacher)]
    for arm in ARMS:
        for name, rival in (("parent", parent), ("l1", teacher)):
            yield f"{arm}_{name}", [(models[arm, seed], rival) for seed in SEEDS]


def contrasts(scores, families):
    from benchmarks.training.rev2_study import paired_gain

    changes = {}
    baseline = np.repeat(scores["parent_l1"], len(SEEDS), axis=0)
    for arm in ("outcome", "imitate", "reverse"):
        name = arm + "_l1"
        changes[name + "_minus_parent_l1"] = paired_gain(scores[name], baseline, families)
    for rival in ("parent", "l1"):
        for arm in ("imitate", "reverse"):
            a, b = "outcome_" + rival, arm + "_" + rival
            changes[a + "_minus_" + b] = paired_gain(scores[a], scores[b], families)
    return changes


def transfer(work, out, models, parent, teacher, source, stage, lane, lanes, guard):
    from benchmarks.training.rev2_study import opening_scores

    suites = work / "v61/suites"
    meta = read(check(suites / "manifest.json", SUITES))
    number = 0
    for suite in BOOKS:
        guard()
        src = check(suites / f"{suite}.json", meta["suites"][suite]["sha256"])
        lines = matches.book(src)
        if len(lines) != COUNT:
            raise ValueError("Wrong supplemental suite size")
        families = [key_at(line, 4) for line in lines]
        folder = out / "matches" / suite
        scores, summaries = {}, {}
        for key, jobs in matchups(models, parent, teacher):
            paths = []
            for candidate, opponent in jobs:
                guard()
                path = folder / f"{key}-{len(paths)}"
                paths.append(path)
                if stage == "matches" and number % lanes == lane:
                    matches.run(candidate, opponent, src, path)
                number += 1
                if stage == "grade":
                    manifest = read(path / "manifest.json")
                    if (manifest["candidate"]["weights_sha256"] != digest(candidate)
                            or manifest["opponent"]["weights_sha256"] != digest(opponent)
                            or manifest["cap"] != q.pairs.CAP or manifest["device"] != "cpu"):
                        raise ValueError("Different transfer players or match protocol")
            if stage == "grade":
                report = matches.aggregate(paths, src, folder / key, group_plies=4)
                scores[key] = opening_scores(paths, report)
                summaries[key] = dict(summary=digest(folder / key / "summary.json"),
                                      bounds=report["observed_score_bounds"], grouped=report["grouped"],
                                      by_seed=scores[key].mean(axis=1).tolist(), incomplete=report["incomplete"])
        if stage == "grade":
            changes = contrasts(scores, families)
            save(out / f"{suite}.json", dict(source=source, suite=digest(src), seeds=list(SEEDS),
                                               scores=summaries, contrasts=changes))
            print(suite, changes["outcome_l1_minus_parent_l1"], flush=True)


def execute(work, contract, contract_sha256, out, stage, stop, lane, lanes):
    if not 0 <= lane < lanes or lanes > 1 and stage not in ("play", "verify", "matches"):
        raise ValueError("Use zero-based lanes only for play, verify and matches")
    stops = [work / name / "control/STOP" for name in ("v27", "v61", "v62", "v63")]

    def guard():
        if any(p.exists() for p in (*stops, work / "v61/STOP", out / "STOP", *stop)):
            raise InterruptedError("Study stopped")

    guard()
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    parent, teacher, rivals, design = frozen(work, contract, contract_sha256, complete=stage == "grade")
    design.update(mlx=mx.__version__)
    guard()
    if stage == "select":
        out.mkdir(parents=True, exist_ok=True)
        return select(work, out, parent, teacher, design, guard)
    selection = out / "selection.json"
    spec = read(selection)
    if design != spec["design"]:
        raise ValueError("Wrong student, contract or rollout environment")
    signature = digest(selection)
    cases = read(check(out / "cases.json", spec["cases"]))
    folder = out / "draws"
    if stage in ("play", "verify"):
        folder.mkdir(exist_ok=True)
        with np.load(check(out / "blocked.npz", spec["blocked"])) as data:
            deny = set(data["keys"].tolist())
        players = None
        if stage == "play":
            players = dict(student=q.actor(parent, "rev2", guard), book=q.actor(rivals["book"], "book_echo", guard),
                           blunder=q.actor(rivals["blunder"], "echo", guard))
        for i, job in enumerate(q.shards(folder, signature, cases)):
            guard()
            if i % lanes == lane:
                q.draw(*job, deny, players)
        return
    data = out / "outcomes.npz"
    marker = data.with_suffix(".json")
    if stage == "pack":
        pack, report = q.collect(folder, signature, cases, guard)
        save(marker, dict(source=signature, sha256=q.publish(data, **pack), student_sha256=digest(parent),
                          teacher_sha256=matches.L1, **report))
        print(report["retained"], report["effects"])
        return
    source = read(marker)
    if (source["source"] != signature or source["student_sha256"] != digest(parent)
            or source["teacher_sha256"] != matches.L1):
        raise ValueError("Wrong outcome archive")
    check(data, source["sha256"])
    for path, job, _ in q.shards(folder, signature, cases):
        guard()
        check(path.with_suffix(".verified"), source["receipts"][path.name])
        q.receipt(path, job)
    fits = out / "updates"
    if stage == "fit":
        from benchmarks.training.rev2_challenge import run
        with trainer_lock(work):
            run(parent, teacher, data, fits, SEEDS, guard)
    models = updates(fits, parent, source, mx.__version__)
    if stage in ("matches", "grade"):
        transfer(work, out, models, parent, teacher, digest(marker), stage, lane, lanes, guard)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--work", type=Path, default=Path("../work"))
    for field in ("contract", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--stop", action="append", type=Path, default=[])
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=1)
    execute(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
