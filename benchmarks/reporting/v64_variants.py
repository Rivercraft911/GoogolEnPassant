"""Use the main development opponents, panels and receipts for cheaper Book variants."""

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_dev_checks as panels, v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import DRAWS, SEED, read
from benchmarks.reporting.rev2_comparison import paired
from benchmarks.reporting.rev2_endpoint_games import paired_change
from benchmarks.reporting.v64_endpoints import RESULTS, RIVALS, baseline
from benchmarks.reporting.v64_panels import cpu_protocol, summarize


def games(work, seed, fits, stop, tag):
    from benchmarks.evaluation.rev2_league import RIVALS as release, opening_book

    control = f"{fits['control'].millions}m"
    starts, sha, families = opening_book(work, "final")
    prior = read(check(RESULTS/"v63-endpoint-games.json", baseline()["sources"]["games"]))
    if (sha, len(families), len(set(families))) != (prior["openings"], prior["starts"], prior["families"]):
        raise ValueError("Changed development starts")
    root = work/"v64/scale-eval/matches"/str(seed)
    records, direct, arrays, changes = {}, {}, {}, {}
    for name, player in fits.items():
        def match(dest, weights, expected):
            stop()
            print(dest.name, flush=True)
            dev.play(player.weights, weights, starts, dest, stop)
            return dev.verify(dest, check(starts, sha), dest/"pooled", player, expected, families, stop)

        records[name] = {}
        key = control if name == "control" else f"{tag}-{name}"
        for rival in RIVALS:
            path, stamp = release[rival]
            records[name][rival], arrays[name, rival] = match(root/f"{key}-vs-{rival}", check(work/path, stamp),
                                                               stamp)
        if name != "control":
            ref = fits["control"]
            direct[name], _ = match(root/f"{key}-vs-book-{control}", ref.weights, ref)
            changes[name] = {r: paired_change(arrays[name, r], arrays["control", r], families) for r in RIVALS}
    return dict(openings=sha, starts=len(families), families=len(set(families)), group_plies=4, cap=dev.CAP,
                bootstrap_seed=SEED, bootstrap_replicates=DRAWS, scores=records, direct=direct, changes=changes)


def evaluate(work, seed, fits, stop, tag, *, loss_only=(), choices=None):
    if (not fits or next(iter(fits)) != "control" or "control" in loss_only
            or not set(loss_only).issubset(fits) or not tag.isalnum()
            or any(not k.isalnum() or f.seed != seed for k, f in fits.items())):
        raise ValueError("Expected the reference followed by same-seed alternatives")
    cache = work/"v64/scale-eval"
    cache.mkdir(parents=True, exist_ok=True)
    boards = {}
    sample, losses = dev.losses(work, cache, fits, stop, by_board=boards, choices=choices)
    if sample["boards"] != baseline()["boards"] or sample["panel"] != baseline()["panel"]:
        raise ValueError("Different scaling panel")
    checks = panels.panels(work)
    protocol = cpu_protocol()
    reports, changes, cases = {}, {}, {}
    playing = {}
    for name, player in fits.items():
        stop()
        reports[name] = dict(**player.sources, positions=player.row["positions"], params=player.row["params"],
                             weights=player.row["weights_sha256"], **losses[name])
        if name != "control":
            changes[name] = dict(kl=paired([boards[name]], [boards["control"]]))
        if name in loss_only:
            continue
        playing[name] = player
        raw, cases[name] = panels.score(player.weights.parent, player.row, checks, cache/"panels", protocol)
        reports[name].update(panels=summarize(cases[name]), checks={k: raw[k]["sha256"] for k in checks})
        if name != "control":
            changes[name].update({k: paired([x], [cases["control"][k]]) for k, x in cases[name].items()})
    results = games(work, seed, playing, stop, tag)
    mark = str(fits["control"].millions)
    reference = read(cache/f"book-{seed}-{mark}m.json")
    panels_report = read(cache/f"book-{seed}-{mark}m-panels.json")
    measured = reports["control"]
    if (any(reference["fits"][mark][k] != measured[k] for k in
            ("weights", "metadata", "kl", "ce", "target_agreement", "teacher_agreement"))
            or reference["games"]["scores"][mark] != results["scores"]["control"]
            or panels_report["protocol"] != protocol or panels_report["stats"][mark] != measured["panels"]
            or panels_report["fits"][mark]["checks"] != measured["checks"]):
        raise ValueError("Control differs from the completed main evaluation")
    stop()
    return dict(role="development", seed=seed, fits=reports, comparisons=changes,
                panel=sample, protocol=protocol, games=results)
