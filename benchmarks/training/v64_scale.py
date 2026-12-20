"""Prepare, audit and finish one local Book schedule on the protected revised data."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, time

import mlx.core as mx
import numpy as np

from benchmarks.data import rev2_scale_cache as cache
from benchmarks.data.rev2_cache import BLOCK, check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.models import rev2 as models
from benchmarks.training import rev2, rev2_prefix, rev2_scale_pair
from benchmarks.training.rev2_confirm import trainer_lock
from gep.training import scale_core
from gep.training.core import save_json

INDEX = "ee67b8376b95027c3fa1f6abdd7311309d9fce4efefe1fc458feac7d4ad519f1"
FIRST = "dc1594560a24bb539df7626ff0b07da7134ab7006c95e35810faed7725c1d1d2"
BUDGETS = (10, 30, 60)
BATCH = 512
WARMUP = 256
WEIGHTS = 982_214


class Progress:
    """Report local activity separately from the last durable training checkpoint."""

    def __init__(self, out, goal, seed):
        self.path = out / "live.json"
        self.progress = dict(goal=goal, seed=seed)
        self.last = None

    def phase(self, phase):
        self.progress.update(phase=phase)
        self.publish(force=True)

    def publish(self, *, force=False):
        if force or self.last is None or monotonic() - self.last >= 12:
            self.last = monotonic()
            save_json(self.path, dict(self.progress, updated=time()))

    def batch(self, start, n, elapsed):
        self.progress.update(positions=start+n, rate=n/max(elapsed, .001))
        self.publish(force=n == BLOCK)


def stages(root, seed, budget):
    if budget not in BUDGETS or type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative seed and a local Book budget")
    def folder(n):
        return root / f"book-{seed}-{n}m"
    i = BUDGETS.index(budget)
    return folder(budget), folder(BUDGETS[i - 1]) if i else None


def guard(work, out):
    for folder in (work/"v27/control", work/"v63/control", work/"v63/scale-cache",
                   work/"v64", work/"v64/scale", out):
        if (folder / "STOP").exists():
            raise SystemExit(f"Stop requested at {folder}")


def trainer_hashes():
    return {mod.__name__: digest(Path(mod.__file__))
            for mod in (rev2, rev2_prefix, models, scale_core)}


def rehearsal(folder, source, dev, seed, device, stop):
    """Compare uninterrupted and restarted Book on real rows with full and short batches."""
    n = 2 * BATCH + BLOCK % BATCH
    count = 8
    with np.load(source, allow_pickle=False) as data:
        small = {k: data[k][:count*n] for k in data.files}
    if len(small["x"]) != count*n or n % BATCH == 0:
        raise ValueError("Need real rows and a short final update")
    shards = []
    for i in range(count):
        p = folder / f"{i}.npz"
        np.savez_compressed(p, **{k: v[i*n:(i+1)*n] for k, v in small.items()})
        shards.append(dict(file=p.name, rows=n, sha256=digest(p)))
    with np.load(dev, allow_pickle=False) as data:
        probe = folder / "panel.npz"
        np.savez(probe, **{k: data[k][:256] for k in data.files})
    manifest = folder / "input.json"
    save(manifest, dict(shards=shards, dev=digest(probe)))
    boundary = {}
    def fit(name, blocks, parent=None):
        def observe(stage, t, panel):
            if (name, stage) in (("short", "saving"), ("resumed", "loaded")) and t.step_number == 9:
                scores, value, _ = t.model(*panel[:4])
                boundary[stage] = [np.asarray(x.astype(mx.float32)).copy() for x in (scores, value)]
        return rev2.fit(manifest, probe, folder/name, size="book", variant="echo",
                        seed=seed, positions=blocks*n, blend=.8, batch=BATCH, warmup=2,
                        share_plateau=True, share_from=parent, check=stop, on_state=observe)
    short = fit("short", 4)
    resumed = fit("resumed", count, folder/"short")
    if set(boundary) != {"saving", "loaded"}:
        raise ValueError("Missing split predictions")
    for a, b in zip(boundary["saving"], boundary["loaded"], strict=True):
        np.testing.assert_array_equal(a, b)
    direct = fit("direct", count)
    if device == "metal":
        fit("repeat", count)
    if (resumed["params"] != WEIGHTS or resumed["share_from"]["steps"] != 9
            or resumed["curve"][:3] != short["curve"][:3]
            or resumed["curve"][3]["tensors_sha256"] == short["curve"][3]["tensors_sha256"]):
        raise ValueError("Missing prefix or incorrectly continued the shorter decay")
    errors = []
    identical = 0
    for x, y in zip(resumed["curve"], direct["curve"], strict=True):
        if any(x[k] != y[k] for k in ("positions", "step", "order", "random_key")):
            raise ValueError("Execution changed block order, step or random state")
        a, b = map(lambda row: np.asarray(row["mean_batch_loss"]), (x, y))
        np.testing.assert_allclose(a, b, atol=.002, rtol=.002)
        errors.append(float(np.max(np.abs(a-b))))
        identical += x["tensors_sha256"] == y["tensors_sha256"]
    with (np.load(folder/"direct/predictions.npz", allow_pickle=False) as a,
          np.load(folder/"resumed/predictions.npz", allow_pickle=False) as b):
        def compare(r):
            if not np.isfinite(r["loss"]).all():
                raise ValueError("Non-finite evaluation")
            return dict(changed=int((a["pred"] != r["pred"]).sum()),
                        max_error=float(np.max(np.abs(a["loss"] - r["loss"]))),
                        mean_error=float(np.mean(np.abs(a["loss"] - r["loss"]))))
        restarted = compare(b)
        repeat = None
        if device == "metal":
            with np.load(folder/"repeat/predictions.npz", allow_pickle=False) as c:
                repeat = compare(c)
        else:
            np.testing.assert_array_equal(a["pred"], b["pred"])
            np.testing.assert_array_equal(a["loss"], b["loss"])
            if identical != count:
                raise ValueError("CPU optimizer state differs after restart")
    return dict(seed=seed, hardware=mx.device_info().get("device_name"), device=device,
                mlx=mx.__version__, numpy=np.__version__, code=trainer_hashes(),
                source=digest(source), dev=digest(dev), split=resumed["share_from"]["steps"],
                rows=n*count, steps=resumed["steps"], short_steps=short["steps"],
                params=resumed["params"], exact_tensor_blocks=identical, blocks=count,
                max_mean_batch_error=max(errors), same_state_moves=len(boundary["loaded"][0]),
                same_state_exact=True, restarted=restarted, uninterrupted_repeat=repeat)


def pilot(work, seed, device, stop):
    folder = work/"v63/scale-cache"
    root = work/"v64/scale"
    proof = root / f"restart-{device}-{seed}.json"
    if not proof.exists():
        target = mx.cpu if device == "cpu" else mx.gpu
        with trainer_lock(work), mx.stream(target), TemporaryDirectory(dir=root) as tmp:
            result = rehearsal(Path(tmp), check(folder/"shard000.npz", FIRST),
                               check(folder/"dev.npz", cache.TRAIN_DEV), seed, device, stop)
            save(proof, result)
            print("Restart", json.dumps(result), flush=True)
    run = read(proof)
    if (run["code"] != trainer_hashes() or run["device"] != device or run["seed"] != seed
            or run["source"] != FIRST or run["dev"] != cache.TRAIN_DEV
            or run["params"] != WEIGHTS or run["same_state_moves"] != 256 or run["same_state_exact"] is not True
            or run["split"] != 9 or run["rows"] != 10496 or run["steps"] != 24 or run["blocks"] != 8
            or run["hardware"] != mx.device_info().get("device_name")
            or run["mlx"] != mx.__version__ or run["numpy"] != np.__version__
            or (device == "cpu" and (run["exact_tensor_blocks"] != 8
                                     or run["restarted"]["changed"] or run["restarted"]["max_error"]))
            or (device == "metal" and run["uninterrupted_repeat"] is None)):
        raise ValueError("Mismatched restart check")
    return digest(proof)


def prepare(work, blocks, stop, phase=lambda _: None):
    folder, pool = work/"v63/scale-cache", work/"v63/scale-holdout"
    manifest, receipt = folder/f"manifest{blocks}.json", folder/f"verified{blocks}-metal.json"
    stop()
    if not manifest.exists():
        phase("labeling")
        cache.run(work, folder, INDEX, blocks, "metal", pool=pool, check_stop=stop)
    stamp = digest(manifest)
    stop()
    phase("audit")
    if not receipt.exists():
        cache.run(work, folder, INDEX, blocks, "metal", pool=pool, verify=stamp, check_stop=stop)
    stop()
    raw = rev2_scale_pair.verify_inputs(folder, stamp, INDEX, digest(receipt), "metal",
                                       stop, blocks=blocks)
    if raw["shards"][0]["sha256"] != FIRST:
        raise ValueError("Unexpected first block")
    return manifest, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "prepare", "fit"))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--budget", type=int, choices=BUDGETS, default=10)
    parser.add_argument("--seed", type=int, default=6411)
    parser.add_argument("--execute", action="store_true", help="Without this, only display the plan")
    args = parser.parse_args()
    work = args.work.resolve()
    root = work/"v64/scale"
    out, parent = stages(root, args.seed, args.budget)
    positions = args.budget * 1_000_000
    blocks = positions // BLOCK
    live = Progress(out, positions, args.seed)
    def stop():
        guard(work, out)
        if live.last is not None:
            live.publish()
    print(args.stage, out, positions, "positions,", blocks, "blocks, parent", parent, flush=True)
    if not args.execute:
        return
    stop()
    root.mkdir(parents=True, exist_ok=True)
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(550 * 2**20)
    check(work/"v63/scale-holdout/summary.json", INDEX)
    if args.stage == "fit" and parent is not None and not (parent / "model.json").is_file():
        raise ValueError("Finish the shorter budget first")
    if args.stage != "prepare":
        cpu_restart = pilot(work, args.seed, "cpu", stop)
        restart = pilot(work, args.seed, "metal", stop)
        if args.stage == "probe":
            return
    out.mkdir(exist_ok=True)
    manifest, receipt = prepare(work, blocks, stop, live.phase)
    if args.stage == "prepare":
        live.phase("prepared")
        return
    with trainer_lock(work):
        stop()
        request = dict(code=trainer_hashes(), selection=INDEX, audit=digest(receipt),
                       manifest=digest(manifest), restart=restart, cpu_restart=cpu_restart,
                       seed=args.seed, positions=positions,
                       device="metal", hardware=mx.device_info().get("device_name"),
                       script=digest(Path(__file__)), parent=digest(parent/"model.json") if parent else None)
        save(out/"request.json", request)
        started = monotonic()
        live.phase("training")
        result = rev2.fit(manifest, manifest.parent/"dev.npz", out,
                          size="book", variant="echo", seed=args.seed, positions=positions,
                          blend=.8, batch=BATCH, warmup=WARMUP, check=stop,
                          share_plateau=True, share_from=parent, on_batch=live.batch)
        if (result["params"] != WEIGHTS or result["steps"] != 977*blocks
                or result["positions"] != positions or result["passes"] != 2
                or len(result["curve"]) != blocks):
            raise ValueError("Unexpected completed model")
        rev2_prefix.validate(out, result, result["curve"], [])
        unique = result["curve"][result.get("share_from", {}).get("positions", 0)//BLOCK:]
        done = dict(request=digest(out/"request.json"), model=digest(out/"model.json"),
                    new_visits=len(unique)*BLOCK, train_s=sum(r["train_s"] for r in unique),
                    dev=result["dev"])
        save(out/"completed.json", done)
        live.phase("finished")
        print("Completed", out.name, round(monotonic()-started, 2), "session s", done, flush=True)


if __name__ == "__main__":
    main()
