"""Bind optional GPU implementations to the exact two calibration runs."""

import math

from benchmarks.evaluation.rev2_matches import digest, read
from benchmarks.training.rev2_cuda_probe import METHODS, ratios, shortlist
from benchmarks.training.rev2_modal import ROOT, sources


def paired_runs(first, second, sizes, variants):
    from benchmarks.training.rev2_cuda_benchmark import qualify
    method = first["screen"]["winner"]
    if (method not in METHODS[1:] or first["mlx"] != second["mlx"]
            or second["job"] != dict(first["job"], seed=6391, implementation=method)):
        raise ValueError("Kernel comparisons differ in method, model library or seed")
    for report, names in ((first, set(METHODS)), (second, {"baseline", method})):
        screen = report["screen"]
        if (set(screen["timings"]) != names or screen["winner"] != method
                or shortlist(ratios(screen["timings"])) != method
                or screen["resume_max_error"] is None or not 0 <= screen["resume_max_error"] < .01
                or not 0 < report["elapsed_s"] <= 600
                or report["job"]["gpu"].split("-")[0].rstrip("!") not in report["device"]):
            raise ValueError("Unverified GPU speed, resume or device")
        measurements = qualify(report)
        for size in sizes:
            row = measurements.get(size)
            if not row or not row["repeat"]:
                raise ValueError(f"{size} has not passed both complete kernel trials")
            if not all(math.isfinite(row[k]) for k in ("speedup", "ce_delta", "hit_delta")):
                raise ValueError("Nonfinite result")
            checks = screen["diagnostics"][method]["parity"][size]
            if set(checks) != {"fp32", "bf16"}:
                raise ValueError("Missing inference checks")
    for variant in variants:
        if not second["variants"].get(variant, {}).get("passed"):
            raise ValueError(f"Unverified accelerated variant {variant}")
    return method


def validated(folders, pilot, gpu, mode, jobs, source, temp):
    """Recompute decisions from original timings. Keep the standard worker hash separate."""
    from benchmarks.training.rev2_cuda_benchmark import nominate, qualify
    first, second = folders
    inputs = read(first / "request.json")
    initial = read(first / "result.json")
    later = read(second / "result.json")
    device = inputs["job"]
    if (device["gpu"] != gpu or device["mode"] != mode or inputs["source"] != source
            or inputs["pilot"] != digest(pilot / "result.json")
            or inputs["probe_source"] != sources(ROOT, temp / "screen", cuda_probe=True)):
        raise ValueError("Kernel timings are for another calibrated worker")
    method = nominate(first, inputs)
    code = temp / "accelerated"
    worker = sources(ROOT, code, cuda_repeat=True)
    second_job = dict(device, seed=6391, implementation=method)
    expected = dict(inputs, repeat_source=worker, screen_sha256=digest(first / "result.json"), job=second_job)
    if (expected != read(second / "request.json") or later["job"] != second_job
            or qualify(later) != read(second / "decision.json")):
        raise ValueError("Different repetition worker, inputs or decision")
    if any(row["auxiliary"] != "none" for row in jobs.values()):
        raise ValueError("Auxiliary loss graphs have no CUDA kernel calibration")
    paired_runs(initial, later, {job["size"] for job in jobs.values()}, {job["variant"] for job in jobs.values()})
    return code, dict(implementation=method, worker=worker, screen=expected["screen_sha256"],
                      repeat=digest(second / "result.json"))
