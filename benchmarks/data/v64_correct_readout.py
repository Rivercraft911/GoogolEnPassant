"""Independent, confidence-matched pairs from the two correction training pools."""

from hashlib import sha256

import numpy as np

from benchmarks.data.v64_correct import BASE, exposed, guard, index, load, parent, root
from benchmarks.data.v64_correct_broad import TRAIN as BROAD
from benchmarks.evaluation.rev2_matches import digest
from benchmarks.evaluation.v64_correct import from_slot, run_grades, verified
from benchmarks.reporting.v64_correct_audit import measured, score, stable
from benchmarks.training.v64_correct import TRAIN


CALIPERS = np.array([.05, .075, .25])
CAP = 1024


def split(families):
    return np.array([sha256(b"v64-readout-1"+k.tobytes()).digest()[0] < 170 for k in families])


def matched(confidence, strata, positive, eligible):
    """Process scarce counterexamples first. Each positive has at most one partner."""
    yes = np.flatnonzero(eligible & positive)
    no = np.flatnonzero(eligible & ~positive)
    choices = {}
    for i in no:
        delta = (confidence[yes]-confidence[i])/CALIPERS
        keep = (strata[yes] == strata[i]) & (np.abs(delta) <= 1).all(1)
        order = np.argsort((delta[keep]**2).sum(1), kind="stable")
        choices[i] = yes[keep][order]
    used, pairs = set(), []
    for i in sorted(no, key=lambda j: len(choices[j])):
        for j in choices[i]:
            if j not in used:
                pairs.append([j, i])
                used.add(j)
                break
    return np.array(pairs, dtype=int).reshape(-1, 2)


def broad_grades(work, shard, data):
    """Recover existing two-stage grades and fill only the missing negative rechecks."""
    from benchmarks.reporting.rev2_scale_labels import rebuild

    folder = root(work, True)
    paths = {}
    slots = dict(archive=data["score"].argmax(1), book=data["book"])
    info = dict(shard=shard, parent=BASE, sample=digest(folder/f"samples/{shard:03d}.npz"))

    def stage(ids, budget, negative=False):
        if not len(ids):
            return np.empty(0)
        guard(work)
        path = folder/f"grades/{shard:03d}-{budget}"
        if negative:
            path = root(work)/f"readout/negative-{shard:03d}"
            run_grades(work, path, info, data, slots, ids.tolist(), budgets=(budget,), workers=1)
        spec, rows = verified(path)
        if (spec["ids"] != ids.tolist() or spec["budgets"] != [budget]
                or any(spec.get(k) != v for k, v in info.items())):
            raise ValueError("Wrong paired decision source")
        paths[path.name] = digest(path/"verified.json")
        changes = []
        for k, (i, r) in enumerate(zip(ids, rows, strict=True)):
            if k % 128 == 0:
                guard(work)
            board = rebuild(data["x"][i], data["aux"][i])
            moves = {name: from_slot(data, i, int(a[i]), board).uci() for name, a in slots.items()}
            if (r["index"] != i or r["row"] != data["source_row"][i] or r["choices"] != moves
                    or set(r["grades"]) != set(moves.values())):
                raise ValueError("Mismatched negative or positive move")
            values = {key: score(r["grades"][move][0]) for key, move in moves.items()}
            changes.append(values["archive"]-values["book"])
        return np.array(changes)

    shared = np.flatnonzero(slots["book"] == data["teacher"].argmax(1))
    delta = np.full((len(data["x"]), 2), np.nan)
    delta[shared, 0] = stage(shared, 4096)
    pos = np.flatnonzero(np.rint(delta[:, 0]*2000) >= 200)
    neg = np.flatnonzero(np.rint(delta[:, 0]*2000) <= -200)
    available = len(neg)
    if len(neg) > CAP:
        neg = np.sort(np.random.default_rng([640331, shard]).choice(neg, CAP, replace=False))
    delta[pos, 1] = stage(pos, 16384)
    delta[neg, 1] = stage(neg, 16384, True)
    return delta, dict(receipts=paths, shallow_negative=available, rechecked_negative=len(neg))


def counts(positive, keep):
    return dict(positive=int((positive & keep).sum()), negative=int((~positive & keep).sum()))


def pool(work):
    chunks, sources = [], {}
    for shard in TRAIN+BROAD:
        guard(work)
        if shard in TRAIN:
            data, points = measured(work, shard)
            delta = points["archive"]-points["book"]
            info = dict(verified=digest(root(work)/f"grades/{shard:03d}/verified.json"))
        else:
            data = load(root(work, True)/f"samples/{shard:03d}.npz")
            delta, info = broad_grades(work, shard, data)
        positive, negative = stable(delta), stable(-delta)
        ids = np.flatnonzero(positive | negative)
        t = data["teacher"][ids].argmax(1)
        a = data["score"][ids].argmax(1)
        if not np.array_equal(data["book"][ids], t) or (a == t).any():
            raise ValueError("Unshared or identical proposal")
        group = np.zeros(len(ids), dtype=int) if shard in TRAIN else 1+(data["score"][ids, t] < 0)
        arrays = {k: data[k][ids] for k in ("x", "aux", "m", "legal", "family")}
        chunks.append(dict(**arrays, favorite=t, alternate=a, positive=positive[ids],
                           confidence=data["teacher"][ids, t], stratum=group*2+data["late"][ids]))
        sources[str(shard)] = dict(**info, positive=int(positive.sum()), negative=int(negative.sum()))
        print(shard, "serious errors and counterexamples", int(positive.sum()), int(negative.sum()), flush=True)
    result = {key: np.concatenate([v[key] for v in chunks]) for key in chunks[0]}
    families = result["family"]
    if len(np.unique(families)) != len(families) or exposed(index(work), families).any():
        raise ValueError("Duplicate or previously trained placement")
    return result, sources


def select(work):
    from benchmarks.training.rev2 import load_model
    from benchmarks.training.rev2_adapt import predict

    data, sources = pool(work)
    train = split(data["family"])
    net = load_model(parent(work))
    for k in ("x", "aux", "m"):
        data[k] = data[k].astype(np.int32)
    logits = predict(net, data, check=lambda: guard(work))
    favorite, alt = data["favorite"], data["alternate"]
    if not np.array_equal(logits.argmax(1), favorite):
        raise ValueError("Frozen Book no longer makes the selected moves")
    gap = logits.max(1, keepdims=True)-logits
    margin = gap[np.arange(len(alt)), alt]
    keep = margin > np.log(2.)
    confidence = np.column_stack([1./np.exp(-gap).sum(1), data["confidence"], margin])
    report = dict(sources=sources, before_margin=counts(data["positive"], np.ones(len(alt), bool)),
                  after_margin=counts(data["positive"], keep))
    groups = []
    for name, part in (("train", train), ("test", ~train)):
        pairs = matched(confidence, data["stratum"], data["positive"], part & keep)
        if not len(pairs):
            raise ValueError("No comparable serious mistakes and counterexamples")
        delta = np.abs(confidence[pairs[:, 0]]-confidence[pairs[:, 1]])
        if len(np.unique(pairs)) != pairs.size or np.any(delta > CALIPERS+1e-6):
            raise ValueError("Matching error")
        report[name] = dict(**counts(data["positive"], part & keep), pairs=len(pairs),
                            mean_difference=delta.mean(0).tolist(), largest_difference=delta.max(0).tolist(),
                            placements_sha256=sha256(data["family"][pairs].tobytes()).hexdigest())
        groups.append(pairs.ravel())
    ids = np.concatenate(groups)
    if len(np.unique(data["family"][ids])) != len(ids):
        raise ValueError("Placement overlap after matching")
    return net, {k: a[ids] for k, a in data.items()}, logits[ids], report
