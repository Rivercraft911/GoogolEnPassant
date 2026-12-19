"""Train a third Echo pass from initialization on the same short schedule as the two-pass controls."""

import argparse
from pathlib import Path

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import rev2_gate as gate
from benchmarks.reporting.rev2_comparison import check_match
from benchmarks.training import rev2_release_budget as budget, rev2_short as short


SHORT = "fb6e08d5e9e6d95bdab0286b00e2bbdc7bdff495b3640c4d6eb010dc4d1bbe97"
SIZES = ("book", "blunder")
ARM = dict(short.RECIPE, variant="repeat")


def compare(folder, control, settings, name):
    base = short.verify(control, name, folder.parent.name, settings["shards"], settings["orders"])
    receipt = read(folder / "receipt.json")
    for key, file in (("request", "request.json"), ("model", "model.json"),
                      ("weights", "model.safetensors"), ("predictions", "predictions.npz")):
        check(folder / file, receipt[key])
    request = read(control / "request.json")
    if read(folder / "request.json") != dict(request, recipe=ARM):
        raise ValueError("Settings or initial parameters differ beyond the pass count")
    model = read(folder / "model.json")
    check_match(model, base)
    if (model["passes"] != 3 or model["variant"] != "repeat" or model["params"] != base["params"]
            or model["blend"] != base["blend"] or model["weights_sha256"] != receipt["weights"]):
        raise ValueError("Incorrect third-pass model")
    return dict(three=receipt, two=read(control / "receipt.json"), init=base["init"],
                update_seconds=[base["train_s"], model["train_s"]])


def main():
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "fit", "grade"))
    for name in ("work", "contract"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--plan-sha256")
    args = parser.parse_args()
    if bool(args.plan_sha256) == (args.stage == "plan"):
        parser.error("Pass the plan digest for fit and grade")
    mx.set_default_device(mx.gpu if args.stage == "fit" else mx.cpu)
    mx.set_cache_limit(550 * 2**20)
    from benchmarks.evaluation.rev2_league import opening_book
    from benchmarks.evaluation import rev2_dev_checks as dev, rev2_release_budget as grade
    from benchmarks.models.rev2 import build
    from benchmarks.training.rev2_confirm import trainer_lock

    work = args.work.resolve()
    pin = args.contract_sha256
    spec = gate.contract_data(args.contract, pin)
    root = work / "v63/third" / pin
    ctrl = work / "v63/short" / pin
    source = work / "v61/data/manifest20.json"
    settings = read(check(ctrl / "plan.json", SHORT))
    if short.design(work, pin, spec, source) != settings:
        raise ValueError("Different one-million control plan")
    openings, sha, families = opening_book(work, "extra")
    lock = dict(short=SHORT, contract=pin, recipe=ARM, players=list(SIZES), role="development", openings=sha,
                starts=len(families), orders=settings["orders"], code=digest(Path(__file__)))

    def guard():
        if any((path/"STOP").exists() for path in (root, ctrl, work/"v63/control", work/"v27/control")):
            raise SystemExit("Stop requested")

    guard()
    with budget.stage_lock(root):
        token = root / "plan.json"
        if args.stage == "plan":
            save(token, lock)
            print("Verified", digest(token))
            return
        if read(check(token, args.plan_sha256)) != lock:
            raise ValueError("Different pass training experiment")
        if args.stage == "fit":
            with trainer_lock(work):
                for name in SIZES:
                    guard()
                    plan = short.schedule(name)
                    short.verify(ctrl / name, name, pin, settings["shards"], lock["orders"])
                    start = budget.initial(lambda: build(name, "repeat"), plan["seed"])
                    if read(ctrl / name / "request.json")["initial"] != start:
                        raise ValueError("Initial tensors changed")
                    budget.fit_stage(work, root / name, spec, source, ARM, plan, lock["orders"],
                                     start, start, "metal", guard)
                    mx.clear_cache()
            return
        report = {}
        for name in SIZES:
            guard()
            trial, base = root / name, ctrl / name
            data = compare(trial, base, settings, name)
            data["games"] = grade.games(trial / "model.safetensors", base / "model.safetensors",
                                        openings, sha, len(families), root / f"games-{name}")
            guard()
            data["panels"] = dev.run(work, [trial], [base], root / f"cases-{name}")["paired"]
            report[name] = data
            print(name, data["games"]["observed_score_bounds"], flush=True)
        save(root / "report.json", dict(plan=args.plan_sha256, results=report))


if __name__ == "__main__":
    main()
