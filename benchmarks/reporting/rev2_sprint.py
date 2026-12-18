"""Fixed comparison matrix and planning arithmetic for an optional one-hour sprint."""
from math import ceil, isfinite

from benchmarks.models.rev2 import SPRINT


SEEDS = {"screen": (6301, 6302), "final": (6311, 6312)}
BOARDS = {"screen": 1_000_000, "final": 5_000_000}
GPUS = {"A100-40GB": .000608, "H100!": .001192, "B200": .002081}
HOST = 2 * .0000131 + 16 * .00000222
GRADER = 2 * .0000131 + 4 * .00000222
LANES = 6
PILOT_S, SPRINT_S = 600, 3000
PILOT_USD = PILOT_S * (sum(GPUS.values()) + len(GPUS) * HOST + GRADER)
RESERVE = 4.


def matrix(stage, challenger=None):
    """Return control-first jobs and all required head-to-head and transfer games."""
    if stage == "screen" and challenger is None:
        designs = SPRINT
    elif stage == "final" and challenger in SPRINT[1:]:
        designs = ("echo", challenger)
    else:
        raise ValueError("Choose one finalist only for the second stage")
    jobs, matches = {}, []
    for variant in designs:
        for seed in SEEDS[stage]:
            for percent in (80, 100):
                key = f"{variant}-{percent}-{seed}"
                jobs[key] = dict(stage=stage, positions=BOARDS[stage], variant=variant,
                                 seed=seed, blend=percent / 100)
                matches.append((key, "l1"))
                if variant != "echo":
                    matches.append((key, f"echo-{percent}-{seed}"))
                elif percent == 100:
                    matches.append((key, f"echo-80-{seed}"))
    return jobs, matches


def rank(jobs, matches, scores):
    """Use conservative score differences when a game hits the ply cap."""
    if set(scores) != set(matches):
        raise ValueError("Incomplete comparison")
    if any(not 0 <= lower <= upper <= 1 for lower, upper in scores.values()):
        raise ValueError("Invalid score bounds")
    rows = {}
    for key, job in jobs.items():
        design = job["variant"]
        if design == "echo":
            continue
        control = key.replace(design + "-", "echo-", 1)
        row = dict(seed=job["seed"], blend=job["blend"],
                   score=scores[key, control][0], vs_l1=scores[key, "l1"][0],
                   echo_vs_l1=scores[control, "l1"][1])
        rows.setdefault(design, []).append(row)
    reports = {}
    for name, group in rows.items():
        points = sum(r["score"] for r in group) / len(group)
        delta = sum(r["vs_l1"] - r["echo_vs_l1"] for r in group) / len(group)
        reports[name] = dict(score=points, gain_vs_l1=delta, pairs=group,
                             eligible=points > .5 and delta >= 0.)
    eligible = [k for k, v in reports.items() if v["eligible"]]
    winner = max(eligible, key=lambda k: (reports[k]["score"], reports[k]["gain_vs_l1"]), default=None)
    return dict(advance=winner, designs=reports)


def estimate(gpu, workers):
    """Worst planned seconds at the requested resources. Excludes external overhead."""
    if gpu not in GPUS or not 1 <= workers <= 10:
        raise ValueError("Invalid fleet")
    return PILOT_USD + SPRINT_S * (workers * (GPUS[gpu] + HOST) + LANES * GRADER)


def plan(reports, cpu_seconds, budget):
    """Choose by waves of whole fits. Reserve a final wave of games after each stage."""
    if not (PILOT_USD + RESERVE < budget <= 32.) or not 0 < cpu_seconds < PILOT_S:
        raise ValueError("Invalid allowance or grading time")
    choices = []
    # The CPU probe plays 32 rather than 128 starts. Include startup in all four blocks.
    game_s = 4 * cpu_seconds
    for gpu, report in reports.items():
        metrics = report["metrics"]
        if (metrics["steps"] != 1954 or report["job"]["gpu"] != gpu
                or set(metrics["variants"]) != set(SPRINT) or set(metrics["parity"]) != {"fp32", "bf16"}):
            raise ValueError("Incomplete hardware probe")
        steps = {k: v["seconds_per_update"] for k, v in metrics["variants"].items()}
        if not all(isfinite(t) and t > 0 for t in [*steps.values(), metrics["fit_s"]]):
            raise ValueError("Invalid hardware timing")
        slow = max(steps.values()) / steps["echo"]
        one = (metrics["fit_s"] * slow + report["setup_s"]) * 1.10
        for workers in range(1, 11):
            total = estimate(gpu, workers)
            if total + RESERVE > budget:
                continue
            times = []
            for fits, grades, scale in ((24, 46, 1), (8, 14, 5)):
                training = ceil(fits / workers) * scale * one
                last = ceil(2 * min(workers, fits) / LANES) * game_s
                grading = scale * one + ceil(grades / LANES) * game_s
                times.append(ceil(max(training + last, grading)))
            choices.append(dict(gpu=gpu, workers=workers, mode=metrics["mode"],
                                usd=round(total, 2), screen_s=times[0], final_s=times[1],
                                total_s=sum(times), fits_hour=sum(times) <= SPRINT_S))
    if not choices:
        return None
    return min(choices, key=lambda r: (r["total_s"], r["usd"]))
