"""Change head count within two Book widths on the four original geometry blocks."""

import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path

import mlx.core as mx

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.training import (metal_backbone, rev2, rev2_prefix, v64_geometry as geometry,
                                  v64_growth, v64_shapes as shapes)
from benchmarks.training.rev2_confirm import trainer_lock
from gep.models.backbone import count_params


PREVIOUS = "78fb5c93851177678c71c51a16ef8df8d5fa27626a08533afb80ab7ab9afde99"
PRIMARY = ("144x9", "128x8")
OPTIONAL = "144x12"
SPECS = {"144x9": shapes.Spec(144, 9, 304, 4, 2), "128x8": shapes.SHAPES["128x8"],
         OPTIONAL: shapes.Spec(144, 12, 304, 4, 2)}
PARAMS = {"144x9": 990_070, "128x8": 975_862, OPTIONAL: 997_958}


class MetalBook(shapes.PlainBook):
    _relative = staticmethod(metal_backbone.relative)


def protocol(work):
    root = work/"v64/geometry"/str(geometry.SEED)
    previous = read(check(root/"all.json", PREVIOUS))
    design, shards, _ = geometry.protocol(work)
    if read(check(root/"study.json", previous["study"])) != design:
        raise ValueError("Different geometry experiment")
    return dict(parent=PREVIOUS, seed=geometry.SEED, source=design["source"], hardware=design["hardware"],
                study=digest(Path(__file__)), loop=digest(Path(v64_growth.__file__)),
                specs={k: asdict(v) for k, v in SPECS.items()}, params=PARAMS), shards, previous


def setup(key, shards, batch=geometry.base.BATCH):
    if key not in SPECS or len({s["rows"] for s in shards}) != 1:
        raise ValueError("Expected a planned shape and equal sized blocks")
    ordinary = geometry.setup("reference", shards, PARAMS[key], batch=batch)
    return dict(ordinary, inference="heads", variant=key, shape=asdict(SPECS[key]))


def load(weights):
    row = read(weights.with_suffix(".json"))
    spec = setup(row["variant"], row["shards"], row["batch"])
    geometry.verify(spec, row)
    model = shapes.PlainBook(SPECS[row["variant"]])
    if weights.suffix != ".safetensors" or count_params(model) != spec["params"]:
        raise ValueError("Expected the recorded player size")
    model.load_weights(str(check(weights, row["weights_sha256"])), strict=True)
    model.eval()
    return model


def build(spec, *, resume=None, factory=MetalBook):
    with shapes.batched_muon():
        trainer = shapes.Trainer("echo", spec["seed"], spec["steps"], "muon", "bf16", spec["warmup"],
                                 resume=resume, model_factory=partial(factory, SPECS[spec["variant"]]))
    if trainer.size != spec["params"] or trainer.model.passes != spec["passes"]:
        raise ValueError("Wrong head configuration")
    return trainer


def train(manifest, out, spec, stop, *, factory=MetalBook):
    if spec != setup(spec["variant"], spec["shards"], spec["batch"]):
        raise ValueError("Unexpected attention comparison")
    out.mkdir(parents=True, exist_ok=True)
    save(out/"request.json", spec)
    state, curve = None, []
    if (out/"progress.json").exists():
        prior = read(out/"progress.json")
        curve = prior["curve"]
        if prior["spec"] != spec or prior["state"] != f"state-{(len(curve)-1)%2}.safetensors":
            raise ValueError("Wrong restart cursor")
        rev2_prefix._cursor(spec, curve, stop)
        state = check(out/prior["state"], prior["sha256"])
    stop()
    trainer = build(spec, resume=state, factory=factory)
    if state:
        rev2_prefix.restore(trainer, curve[-1])
    live = geometry.base.Progress(out, spec["positions"], spec["seed"])
    v64_growth.train_blocks(manifest, out, spec, 2, geometry.N, trainer, curve, live, stop)
    stop()
    weights = out/"model.safetensors"
    if not (out/"model.json").exists():
        trainer.save(weights, weights_only=True)
        save(out/"model.json", dict(**spec, curve=curve, weights_sha256=digest(weights),
                                     train_s=sum(r["train_s"] for r in curve)))
    row = read(out/"model.json")
    geometry.verify(spec, row)
    if (row["curve"] != curve or rev2.fingerprint(load(weights).parameters())
            != rev2.fingerprint(trainer.params["weights"])):
        raise ValueError("Export differs from final weights")
    live.phase("finished")


def eligible(report, old, study, primary):
    """Require the nine-head comparison against the original player on the same panel."""
    ref, current = report["fits"]["reference"], report["fits"][PRIMARY[0]]
    return (report["study"] == study and report["parent"] == PREVIOUS and ref == old["fits"]["reference"]
            and current["weights"] == primary and report["protocol"] == old["protocol"]
            and 0 <= current["kl"] <= .99*ref["kl"])


def run(work, extension):
    root = work/"v64/heads"/str(geometry.SEED)
    stop = partial(geometry.base.guard, work, root)
    stop()
    design, shards, previous = protocol(work)
    if mx.device_info().get("device_name") != design["hardware"]:
        raise ValueError("Use the original GPU")
    root.mkdir(parents=True, exist_ok=True)
    save(root/"study.json", design)
    if extension and not eligible(read(root/"primary.json"), previous, digest(root/"study.json"),
                                  digest(root/PRIMARY[0]/"model.safetensors")):
        raise ValueError("Nine heads did not lower policy KL by one percent")
    manifest = check(work/"v63/scale-cache/manifest20.json", design["source"]["manifest"])
    for key in (OPTIONAL,) if extension else PRIMARY:
        stop()
        train(manifest, root/key, setup(key, shards), stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--extension", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    print("Two million positions per fit", (OPTIONAL,) if args.extension else PRIMARY)
    if args.execute:
        with trainer_lock(work):
            mx.set_default_device(mx.gpu)
            mx.set_cache_limit(550*2**20)
            run(work, args.extension)


if __name__ == "__main__":
    main()
