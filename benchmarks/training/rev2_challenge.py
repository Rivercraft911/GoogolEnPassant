"""Learn a preference at student–teacher disagreements from independent game finishes."""

import argparse
import hashlib
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.evaluation.rev2_matches import L1, l1_long
from benchmarks.training.rev2 import checked, fingerprint, load_model, read
from benchmarks.training.rev2_adapt import FIELDS, predict
from benchmarks.training.rev2_preferences import adapt
from gep.training.core import digest, save_json


ARMS = ("outcome", "imitate", "reverse")
BATCH, RATE = 64, .00003


def targets(terminal, student, arm):
    """Use the same gap magnitude in all arms. Student is a randomized slot, zero or one."""
    scores = np.asarray(terminal)
    student = np.asarray(student)
    if (arm not in ARMS or scores.ndim != 4 or scores.shape[1:] != (4, 2, 2)
            or not len(scores) or student.shape != (len(scores),)
            or not np.isin(scores, [0, .5, 1]).all() or not np.isin(student, [0, 1]).all()):
        raise ValueError("Expected four complete repetitions, two alternatives and two rivals")
    means = scores.mean(axis=(1, 3))
    gap = means[:, 0] - means[:, 1]
    if arm == "imitate":
        gap = np.where(student == 1, 1., -1.) * np.abs(gap)
    elif arm == "reverse":
        gap = -gap
    return ((1. + gap) / 2).astype(np.float32)


def check_proposals(data, prior, teacher):
    """Verify both alternatives by rescoring the recorded roots before any update."""
    legal, slots, student = (data[k] for k in ("legal", "indices", "student"))
    n = len(legal)
    if (legal.dtype != bool or prior.shape != legal.shape or teacher.shape != legal.shape
            or slots.shape != (n, 2) or slots.dtype.kind not in "iu" or student.shape != (n,)
            or student.dtype.kind not in "iu" or not np.isin(student, [0, 1]).all()
            or (slots[:, 0] == slots[:, 1]).any() or (slots < 0).any() or (slots >= legal.shape[1]).any()
            or not np.take_along_axis(legal, slots, axis=1).all()):
        raise ValueError("Invalid paired alternatives")
    for scores, position in ((prior, student), (teacher, 1 - student)):
        selected = slots[np.arange(n), position]
        greedy = np.where(legal, scores, -np.inf).argmax(axis=1)
        if not np.isfinite(scores[legal]).all() or not np.array_equal(greedy, selected):
            raise ValueError("Recorded alternative differs from the frozen player's choice")


def run(parent, teacher, data, out, seeds, check):
    check()
    source = read(data.with_suffix(".json"))
    meta = read(parent.with_suffix(".json"))
    if (meta["size"] != "blunder" or meta["seed"] != 6211 or meta["positions"] != 10_000_000
            or source["student_sha256"] != digest(parent) or source["teacher_sha256"] != L1):
        raise ValueError("Expected the first confirmed Blunder and L1-long")
    with np.load(checked(data, source["sha256"])) as f:
        pack = dict(f)
    n = len(pack["x"])
    if (not n or len(set(pack["game"])) != n or any(len(v) != n for v in pack.values())
            or len({row.tobytes() for row in pack["x"]}) != n):
        raise ValueError("Expected distinct source games and decision boards")
    prior = predict(load_model(parent), pack, batch=BATCH, check=check)
    teacher_net = l1_long(checked(teacher, L1))
    rows = []
    for i in range(0, n, BATCH):
        check()
        logits = teacher_net(*(mx.array(pack[k][i:i + BATCH]) for k in FIELDS))[0]
        rows.append(np.asarray(logits))
    check_proposals(pack, prior, np.concatenate(rows))
    for j, seed in enumerate(seeds):
        order = np.random.default_rng(seed).permutation(n).astype(np.int32)
        for arm in (ARMS if not j % 2 else ARMS[::-1]):
            check()
            dest = out / f"blunder-{arm}-{seed}"
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / "model.safetensors"
            record = dest / "model.json"
            spec = {k: meta[k] for k in ("inference", "size", "variant", "passes", "params")}
            spec.update(parent_sha256=meta["weights_sha256"], proposal_sha256=L1,
                        train_sha256=source["sha256"], seed=seed, arm=arm, positions=n,
                        order=hashlib.sha256(order.tobytes()).hexdigest(), batch=BATCH,
                        rate=RATE, optimizer="adam", precision="fp32", mlx=mx.__version__)
            if record.exists():
                row = read(record)
                if any(row[k] != v for k, v in spec.items()):
                    raise ValueError("Wrong existing comparison")
                checked(path, row["weights_sha256"])
                continue
            net = load_model(parent)
            y = targets(pack["terminal"], pack["student"], arm)
            info = adapt(net, pack, prior, y, order, batch=BATCH, rate=RATE, check=check)
            net.save_weights(str(path))
            clone = load_model(parent)
            clone.load_weights(str(path), strict=True)
            if fingerprint(clone.parameters()) != fingerprint(net.parameters()):
                raise ValueError("Student parameters changed on reload")
            save_json(record, dict(**spec, **info, weights_sha256=digest(path)))
            print(dest, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "teacher", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[6241, 6242])
    parser.add_argument("--stop", action="append", type=Path, default=[])
    options = parser.parse_args()
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550 * 2**20)

    def guard():
        if any(file.exists() for file in options.stop):
            raise SystemExit("Stop requested")

    run(options.parent, options.teacher, options.data, options.out, options.seeds, guard)
