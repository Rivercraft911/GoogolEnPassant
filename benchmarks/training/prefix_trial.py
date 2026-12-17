"""Screen SharedRead on the first 64 updates of a matched CompactReply run."""
import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from gep.training.scale import archive, commit
from gep.training.scale_core import Trainer, run_steps
from gep.evaluation.scale_eval import evaluate
from gep.training.core import digest, labeled, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "control", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    conf = json.loads((args.control / "config.json").read_text())
    expected = dict(batch=1024, rows=500000, steps=9780, optimizer="muon", precision="bf16",
                    warmup=500, arms=["compact-reply"], mlx=mx.__version__)
    if any(conf[k] != value for k, value in expected.items()):
        raise ValueError("Expected a matched 10M CompactReply run")
    path, sha = archive(args.data, "part00", conf["rows"], 0)
    dev, _ = archive(args.data, "dev", 32768, 0)
    order = np.random.default_rng([conf["seed"], 0]).permutation(conf["rows"]).astype(np.int32)
    pins = dict(sha256=sha, order=hashlib.sha256(order.tobytes()).hexdigest())
    if pins != json.loads((args.control / "part00.json").read_text()):
        raise ValueError("The data or order differ")
    old = args.control / "compact-reply" / "model-65536.safetensors"
    marker = json.loads(old.with_suffix(".json").read_text())
    if marker["step"] != 64 or digest(old) != marker["weights_sha256"]:
        raise ValueError("Unverified control")
    args.out.mkdir(parents=True, exist_ok=False)
    player = Trainer("shared-read", conf["seed"], conf["steps"], conf["optimizer"],
                     conf["precision"], conf["warmup"])
    inputs = labeled(path)
    losses = run_steps(player, inputs, mx.array(order[:65536]), conf["batch"],
                       lambda step, count, loss: print(step, count, flush=True))
    if player.step_number != marker["step"]:
        raise RuntimeError("Unexpected update count")
    rec = commit(player, args.out, 65536, None, dict(policy=float(losses[-8:, 0].mean())))
    report = evaluate({"shared-read": args.out / rec["weights"], "compact-reply": old}, dev)
    report.update(seed=conf["seed"], first_shard=pins, seen=65536, steps=64,
                  parameters=player.size, note="Early warmup smoke test on development positions only.")
    save_json(args.out / "result.json", report)
    print(report)


if __name__ == "__main__":
    main()
