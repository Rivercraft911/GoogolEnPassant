"""Test a fixed tie-break on unused late disagreements. No fitting or move search."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, load, read, save
from benchmarks.selfplay import rev2_question as q
from benchmarks.training.rev2_question import frozen

SELECTION = "6e3e24958747a0bfe34fae22121a9a26dcd7c099e2e6b2f8a4840b03f074d7b5"
OUTCOMES = "ef79330899b07cda7549ba0efcbbdcd71b65d265292cfea4a726706e9d098a07"
SEED = 624016
EXPECTED = 643


def margin(terminal, student):
    """Student minus L1 by game and rival, with four paired finishes per proposed move."""
    t = np.asarray(terminal, dtype=np.float64)
    slot = np.asarray(student, dtype=np.int64)
    if (t.ndim != 4 or t.shape[1:] != (4, 2, 2) or not len(t) or slot.shape != (len(t),)
            or not np.isin(t, [0, .5, 1]).all() or not np.isin(student, [0, 1]).all()):
        raise ValueError("Expected complete paired games with random proposal slots")
    return (t[:, :, 1] - t[:, :, 0]).mean(axis=1) * (2 * slot[:, None] - 1)


def score(terminal, student):
    gap = margin(terminal, student)
    use_student = gap > 0
    change = (use_student * gap[:, ::-1]).mean(axis=1)
    rng = np.random.default_rng(SEED)
    samples = np.empty(20_000)
    for start in range(0, len(samples), 128):
        block = samples[start:start + 128]
        ids = rng.integers(len(gap), size=(len(block), len(gap)))
        block[:] = change[ids].mean(axis=1)
    ci = np.quantile(samples, [.025, .975]).tolist()
    return dict(games=len(gap), changed=int(use_student.sum()), tied=int((gap == 0).sum()),
                points=float(change.mean()), ci95=ci, positive=ci[0] > 0, bootstrap=len(samples), seed=SEED)


def observed(chooser, moves):
    """Remember late decisions without changing the original inference batches."""
    def predict(boards):
        played = list(chooser(boards))
        for b, move in zip(boards, played, strict=True):
            if b.occupied.bit_count() <= 12:
                key = tuple(m.uci() for m in b.move_stack)
                if key in moves:
                    raise ValueError("Repeated history")
                moves[key] = move.uci()
        return played

    return predict


def unused(games, chosen, student, teacher):
    seen = {g["game"] for g in chosen}
    if len(seen) != len(chosen) or student.keys() != teacher.keys():
        raise ValueError("Wrong original sample or missing proposal")
    cases = []
    for game in games:
        key = tuple(game["line"])
        if game["game"] in seen or key not in student or student[key] == teacher[key]:
            continue
        slot = int(q.pairs.rng(q.SELECT, game["game"], 2).integers(2))
        moves = [student[key], teacher[key]]
        cases.append(dict(**game, late=True, student=slot, moves=moves[::-1] if slot else moves))
    if len(cases) != EXPECTED or len({c["game"] for c in cases}) != EXPECTED:
        raise ValueError("Expected exactly the unused late games")
    return cases


def select(work, base, out, original, parent, teacher, guard):
    games, deny, hits, masks = q.reserve(work, guard)
    student_moves, teacher_moves = {}, {}
    picked, counts = q.choose(games, deny, hits, observed(load(parent)[0], student_moves),
                              observed(load(teacher)[0], teacher_moves), guard)
    if (masks != original["masks"] or counts != original["counts"]
            or picked != read(check(base/"cases.json", original["cases"]))):
        raise ValueError("Could not reproduce the original study")
    cases = unused(games, picked, student_moves, teacher_moves)
    save(out/"cases.json", cases)
    save(out/"selection.json", dict(source=SELECTION, outcomes=OUTCOMES, cases=digest(out/"cases.json"),
                                    selected=len(cases), protocol=digest(Path(__file__))))
    print("Unused late disagreements", len(cases), digest(out/"selection.json"))


def finish(out, cases, signature, jobs, deny, guard):
    scores = np.full((len(cases), len(q.DRAWS), 2, 2), np.nan)
    omissions, stamps = Counter(), {}
    for path, job, part in jobs:
        guard()
        q.draw(path, job, part, deny, None)
        receipt = q.receipt(path, job)
        stamps[path.name] = digest(path.with_suffix(".verified"))
        for i, (value, _) in enumerate(zip(receipt["outcomes"], part, strict=True), job["start"]):
            if isinstance(value, str):
                omissions[value] += 1
            else:
                scores[i, q.DRAWS.index(job["seed"])] = value
    good = np.isfinite(scores).all(axis=(1, 2, 3))
    slots = np.array([g["student"] for g in cases])
    result = score(scores[good], slots[good])
    save(out/"report.json", dict(selection=SELECTION, original=OUTCOMES, held_out=signature,
                                 protocol=digest(Path(__file__)), receipts=stamps, selected=len(cases),
                                 missing=int((~good).sum()), omitted_draws=dict(omissions), result=result))
    print(result)


def main():
    import mlx.core as mx

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("select", "play", "grade"))
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--contract", required=True, type=Path)
    p.add_argument("--contract-sha256", required=True)
    p.add_argument("--selection-sha256", help="Digest printed by select, required for play and grade")
    args = p.parse_args()
    if (args.stage == "select") == bool(args.selection_sha256):
        p.error("Pass --selection-sha256 only for play and grade")
    work = args.work.resolve()
    base = work/"v63/question"
    out = work/"v63/late"
    out.mkdir(exist_ok=True)

    def guard():
        if any(p.exists() for p in (out/"STOP", base/"STOP", work/"v63/control/STOP", work/"v27/control/STOP")):
            raise SystemExit("Stop requested")

    guard()
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    parent, teacher, rivals, design = frozen(work, args.contract, args.contract_sha256, complete=True)
    original = read(check(base/"selection.json", SELECTION))
    check(base/"outcomes.json", OUTCOMES)
    if dict(design, mlx=mx.__version__) != original["design"]:
        raise ValueError("Wrong players or protocol")
    if args.stage == "select":
        return select(work, base, out, original, parent, teacher, guard)

    spec = read(check(out/"selection.json", args.selection_sha256))
    if (spec["source"] != SELECTION or spec["outcomes"] != OUTCOMES
            or spec["protocol"] != digest(Path(__file__)) or spec["selected"] != EXPECTED):
        raise ValueError("Wrong reserved sample")
    cases = read(check(out/"cases.json", spec["cases"]))
    chosen = read(check(base/"cases.json", original["cases"]))
    ids = {g["game"] for g in cases}
    if (len(cases) != EXPECTED or len(ids) != EXPECTED or ids.intersection(g["game"] for g in chosen)
            or any(q.history(g, audit=True).occupied.bit_count() > 12 for g in cases)):
        raise ValueError("Overlap or wrong material group")
    with np.load(check(base/"blocked.npz", original["blocked"]), allow_pickle=False) as data:
        deny = set(data["keys"].tolist())
    signature = args.selection_sha256
    folder = out/"draws"
    folder.mkdir(exist_ok=True)
    jobs = q.shards(folder, signature, cases)
    if args.stage == "grade":
        return finish(out, cases, signature, jobs, deny, guard)
    players = dict(student=q.actor(parent, "rev2", guard), book=q.actor(rivals["book"], "book_echo", guard),
                   blunder=q.actor(rivals["blunder"], "echo", guard))
    for job in jobs:
        guard()
        q.draw(*job, deny, players)


if __name__ == "__main__":
    main()
