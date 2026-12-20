"""Play matched Book updates and check tactics, conversion and held-out archive choices."""

import argparse
import hashlib
from pathlib import Path

import chess
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.v64_correct import BASE, cpu, guard, load, parent, root, store
from benchmarks.evaluation import rev2_matches as games
from benchmarks.evaluation.v64_correct import run_grades
from benchmarks.training.v64_correct import ARMS, BATCH, PANEL, POSITIONS, RATE, SEEDS, model_path


SCREEN = "b2ef64ad28677092159d67fbdbe24a27c8b00d7de321d8750916cb09ae2eacc3"
DEV_BOOK = "481b0e7c2e97c57c1c4b498583ea340b82567f8bce7d5638503a9fd299166539"
PAIRS = (("edited", "unedited"), ("edited", "replay"), ("edited", "parent"),
         *((a, b) for b in ("l1", "pawn") for a in ARMS))


def screen(work, broad):
    if broad:
        return check(work/"v61/openings/dev.json", DEV_BOOK)
    return check(work/"v63/openings/screen.json", SCREEN)


def player(work, arm, seed=None, *, broad=False):
    if arm == "parent":
        return parent(work)
    if arm == "l1":
        return check(work/"v23/kilroy/weights.safetensors", games.L1)
    if arm == "pawn":
        return check(work/"weights/pawn-1m.safetensors", games.PAWN)
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError("Unknown arm or training order")
    path = model_path(work, arm, seed, broad=broad)
    info = games.read(path.with_suffix(".json"))
    order = np.random.default_rng(seed).permutation(POSITIONS).astype(np.int32)
    expected = dict(seed=seed, arm=arm, parent=BASE, inference="rev2", device="cpu", size="book",
                    variant="echo", params=982214, passes=2, positions=POSITIONS, batch=BATCH,
                    steps=POSITIONS//BATCH, optimizer="adam", rate=RATE, precision="fp32",
                    order=hashlib.sha256(order).hexdigest(), train_sha256=games.digest(root(work, broad)/"train.npz"))
    if (info.get("study") == "broad") != broad or any(info[k] != v for k, v in expected.items()):
        raise ValueError("Unmatched continuation")
    return check(path, info["weights_sha256"])


class Guarded:
    """Allow campaign stops between neural batches, including puzzle and game loops."""

    def __init__(self, work, policy):
        self.work = work
        self.policy = policy

    def __call__(self, *args):
        guard(self.work)
        return self.policy(*args)

    def eval(self):
        self.policy.eval()


def panels(work, roster, *, broad=False):
    import mlx.core as mx
    from benchmarks.evaluation import rev2_dev_checks as dev

    protocol = dict(sources=dev.SOURCES, mlx=mx.__version__, chess=chess.__version__,
                    numpy=np.__version__, evaluator=games.digest(Path(dev.__file__)), device="cpu")
    checks = {key: lambda net, evaluate=evaluate: evaluate(Guarded(work, net))
              for key, evaluate in dev.panels(work).items()}
    directory = root(work, broad)/"checks"
    for name, path in roster.items():
        guard(work)
        meta = games.read(path.with_suffix(".json"))
        stats, outcomes = dev.score(path.parent, meta, checks, directory/"cache", protocol)
        games.save(directory/f"{name}.json", dict(stats=stats, outcomes=outcomes))


def play(work, first, second, seed, *, broad=False):
    import mlx.core as mx
    guard(work)
    openings = screen(work, broad)
    book = games.book(openings)
    if len(book) != (128 if broad else 96):
        raise ValueError("Unexpected development starts")
    paths = [player(work, name, seed, broad=broad) for name in (first, second)]
    (left, a), (right, b) = map(games.load, paths)
    manifest = dict(candidate=a, opponent=b, openings_sha256=games.digest(openings), cap=320,
                    device="cpu", mlx=mx.__version__, python_chess=chess.__version__,
                    block_size=games.BLOCK, rules="Greedy first maximum, queen promotions, "
                                                 "immediate draw claims, no search")
    out = root(work, broad)/f"games/{first}-vs-{second}-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    games.save(out/"manifest.json", manifest)
    _, result = games.blocks(out, book, manifest, (Guarded(work, left), Guarded(work, right)))
    print(out.name, result["observed_score_bounds"], flush=True)


def choices(work, roster, *, broad=False, workers=1):
    from benchmarks.training.rev2 import load_model
    from benchmarks.training.rev2_adapt import predict

    out = root(work, broad)
    path = out/"eval.npz"
    data = load(path)
    subset = {k: data[k].astype(np.int32) for k in ("x", "aux", "m")}
    subset["legal"] = data["legal"]
    slots = dict(archive=data["score"].argmax(1), teacher=data["teacher"].argmax(1))
    inputs = dict(sample=games.digest(path), weights={k: games.digest(v) for k, v in roster.items()})
    cached = out/"eval-choices.npz"
    if cached.with_suffix(".json").exists():
        prior = games.read(cached.with_suffix(".json"))
        if any(prior.get(k) != v for k, v in inputs.items()):
            raise ValueError("Stale choice cache")
        slots = load(cached)
    else:
        for name, model in roster.items():
            logits = predict(load_model(model), subset, check=lambda: guard(work))
            slots[name] = logits.argmax(1)
            print("Scored", name, len(logits), flush=True)
        store(cached, slots, inputs)
    if not np.array_equal(slots["parent"][:PANEL[0]], slots["teacher"][:PANEL[0]]):
        raise ValueError("Parent differs from hard sample selection")
    run_grades(work, out/"eval-grades", dict(**inputs, choices=games.digest(cached)), data,
               slots, list(range(sum(PANEL))), budgets=(16_384,), workers=workers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--stage", choices=("parent", "panels", "games", "choices"), required=True)
    p.add_argument("--seed", choices=SEEDS, type=int)
    p.add_argument("--broad", action="store_true")
    p.add_argument("--workers", choices=(1, 2), type=int, default=1,
                   help="Single-threaded Stockfish workers for the choices stage")
    args = p.parse_args()
    work = args.work
    cpu()
    guard(work)
    seeds = (args.seed,) if args.seed is not None else SEEDS
    if args.stage == "games":
        for seed in seeds:
            for a, b in PAIRS:
                play(work, a, b, seed, broad=args.broad)
        return
    roster = {"parent": parent(work)}
    if args.stage != "parent":
        roster.update({f"{a}-{s}": player(work, a, s, broad=args.broad) for s in seeds for a in ARMS})
    if args.stage == "choices":
        if args.seed is not None:
            raise ValueError("Grade all models together")
        choices(work, roster, broad=args.broad, workers=args.workers)
    else:
        panels(work, roster, broad=args.broad)


if __name__ == "__main__":
    main()
