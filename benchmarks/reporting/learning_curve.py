"""Read training events and development summaries only. See docs/training/learning-curve.md."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path


def updates(seen, cfg):
    """Count a short batch at the end of each shard, including after resumption."""
    shards, rows = divmod(seen, cfg["rows"])
    batch = cfg["batch"]
    return shards * ((cfg["rows"] + batch - 1) // batch) + (rows + batch - 1) // batch


def next_lr(step, cfg):
    """Phase and multiplier for the next update, matching gep.training.scale_core.make_optimizer."""
    steps = cfg["steps"]
    end = int(steps * .75)
    warm = min(cfg["warmup"], max(1, end // 2))
    if step >= steps:
        return "done", None
    if step < warm:
        return "warmup", step / warm
    if step < end:
        return "flat", 1.
    return "decay", (steps - step) / (steps - end)


def load_run(root):
    cfg = json.loads((root / "config.json").read_text())
    if updates(cfg["target"], cfg) != cfg["steps"]:
        raise ValueError(f"Inconsistent schedule in {root}")
    # Ignore an incomplete trailing line while the trainer appends to this file.
    text = (root / "events.jsonl").read_text()
    log = [json.loads(line) for line in text.split("\n")[:-1] if line]
    if not log:
        raise ValueError(f"No events yet in {root}")
    dev = {}
    for p in root.glob("dev-*.json"):
        dev[int(p.stem.split("-")[1])] = json.loads(p.read_text())
    return cfg, log, dev


def progress_at(events, at):
    # Keep the latest counter per model, including a reset on resumption.
    return {arm: n for time, arm, n in events if time <= at}


def snapshot(roots, pilots=()):
    rows, events, saved, checks = {}, [], {}, set()
    start = last = None
    for root in [*roots, *pilots]:
        cfg, log, dev = load_run(root)
        for key, report in dev.items():
            checks.add((report["sha256"]["boards"], report["arms"][cfg["arms"][0]]["n"]))
        for name in cfg["arms"]:
            if name in rows:
                raise ValueError(f"Duplicate arm {name}")
            rows[name] = dict(cfg=cfg, pilot=root in pilots, status=log[-1]["event"],
                              scores={n: d["arms"][name]["accuracy"] for n, d in sorted(dev.items())})
        for e in log:
            t = datetime.fromisoformat(e["time"])
            start = min(start, t) if start else t
            last = max(last, t) if last else t
            if e["event"] in ("training", "update", "checkpoint"):
                events.append((t, e["arm"], e["seen"]))
            if e["event"] == "checkpoint":
                if e["step"] != updates(e["seen"], cfg):
                    raise ValueError(f"Unexpected step count in {root}")
                saved[e["arm"]] = e["seen"]
    if len(checks) > 1:
        raise ValueError("Development sets differ across runs")
    now = progress_at(events, last)
    left = 0
    for name, row in rows.items():
        cfg = row.pop("cfg")
        seen = now.get(name, 0)
        step = updates(seen, cfg)
        phase, fraction = next_lr(step, cfg)
        if not row["pilot"]:
            left += cfg["target"] - seen
        row.update(seen=seen, saved=saved.get(name, 0), step=step, steps=cfg["steps"],
                   next_phase=phase, next_lr_fraction=fraction)
    # Use a shared wall clock. Summing individual peak rates would count inactive workers.
    pace = []
    for minutes in (5, 10, 15, 20, 25):
        since = last - timedelta(minutes=minutes)
        if since < start:
            continue
        delta = sum(now.values()) - sum(progress_at(events, since).values())
        if delta > 0:
            rate = delta / (minutes * 60)
            pace.append(dict(minutes=minutes, examples_s=round(rate), hours_left=round(left / rate / 3600, 2)))
    return dict(as_of=last.isoformat(), players=rows, examples_left=left, pace=pace)


def render(data):
    print("Last recorded event", data["as_of"])
    print(f"{'Player':25} {'Seen':>10} {'Saved':>10} {'Updates':>11} {'Next LR':>15}  Development accuracy")
    for name, r in data["players"].items():
        lr = r["next_phase"]
        if r["next_lr_fraction"] is not None:
            lr += f" {r['next_lr_fraction']:.1%}"
        dev = "  ".join(f"{n:,} {x:.2%}" for n, x in r["scores"].items())
        label = name + ("*" if r["pilot"] else "")
        print(f"{label:25} {r['seen']:10,} {r['saved']:10,} {r['step']:6}/{r['steps']:<4} {lr:>15}  {dev}")
    print(f"Remaining training examples {data['examples_left']:,} (* pilot excluded from future work)")
    for w in data["pace"]:
        print(f"{w['minutes']:2} min   {w['examples_s']:5,} examples/s   {w['hours_left']:.2f} h remaining")
    if not data["pace"] and data["examples_left"]:
        print("Insufficient recent progress for a time estimate.")
    print("Assumes continued training at each observed rate. Windows overlap. Allow extra time for")
    print("pauses, final evaluation and changes in workload. These logs cannot confirm a live process.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--pilot", action="append", default=[], type=Path,
                        help="Include a finished pilot in past throughput only")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = snapshot(args.runs, args.pilot)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        render(result)
