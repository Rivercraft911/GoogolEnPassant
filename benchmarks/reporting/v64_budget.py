"""Compare the 10M twelve-head network to 12M ordinary Book at measured cost."""
import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.evaluation import rev2_matches as arena, v64_endpoints as dev
from benchmarks.evaluation.rev2_league import RIVALS, opening_book
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting import v64_attention as heads, v64_extra as extra, v64_geometry as geo
from benchmarks.reporting.rev2_endpoint_games import paired_change
from benchmarks.training import rev2, v64_budget as fit


def prices(fits, labels):
    records = {}
    for key, player in fits.items():
        row = player.row
        blocks = row["shards"]
        times = [s["seconds"] for s in labels[:len(blocks)]]
        if (not blocks or len(blocks) != len(row["curve"]) or len(times) != len(blocks)
                or any(a["sha256"] != b["sha256"] for a, b in zip(blocks, labels))
                or sum(block["train_s"] for block in row["curve"]) != row["train_s"]
                or not all(0 < s < np.inf for s in [*times, row["train_s"]])):
            raise ValueError("Mismatched timing or labels")
        records[key] = dict(labels=sum(times), updates=row["train_s"], total=sum(times)+row["train_s"])
    times = [records[k]["total"] for k in ("twelve", "fresh")]
    ratio = max(times)/min(times)
    return dict(players=records, ratio=ratio, within_five_percent=ratio <= 1.05)


def games(work, root, players, model, previous, stop):
    _, _, banned, original = extra.cohort(work, 60)
    starts, sha, families = opening_book(work, "extra")
    extra.verify_book(arena.book(check(starts, sha)), families, original)
    if sha != banned["v63/extra/book.json"] or sha != previous["openings"]:
        raise ValueError("Different opening book")
    rivals = ("l1", "pawn")
    agents = {k: arena.load(check(work/RIVALS[k][0], RIVALS[k][1])) for k in rivals}
    agents.update({k: arena.load(players[k].weights) for k in ("six", "fresh")})
    agents["twelve"] = geo.agent(players["twelve"], model, stop)
    scores, arrays = {}, {}
    for a, b in (("twelve", "fresh"), ("fresh", "six"), ("fresh", "l1"), ("fresh", "pawn")):
        key = f"{a}-{b}"
        expected = (players[a], players[b] if b in players else RIVALS[b][1])
        scores[key], arrays[key] = geo.match(root/"games"/key, agents[a], agents[b], starts, sha,
                                              families, stop, expected)
        print(key, scores[key]["observed_score_bounds"], flush=True)
    for rival in rivals:
        for key, dest in (("six", work/f"v64/extra-eval/matches/{fit.depth.SEED}/10m-vs-{rival}"),
                          ("twelve", work/f"v64/attention/evaluation/longer/games/twelve-{rival}")):
            name = key+"-"+rival
            scores[name], arrays[name] = dev.verify(dest, check(starts, sha), dest/"pooled", players[key],
                                                     RIVALS[rival][1], families, stop)
            if scores[name] != previous["trials"]["longer"]["games"]["scores"][name]:
                raise ValueError("Replayed opponent score differs")
    changes = {a+"-"+b: {r: paired_change(arrays[a+"-"+r], arrays[b+"-"+r], families)
                           for r in rivals} for a, b in (("twelve", "fresh"), ("fresh", "six"))}
    if any(row["attempted"] != 640 for row in scores.values()):
        raise ValueError("Missing opening or color")
    return dict(scores=scores, changes=changes, starts=len(families), families=len(set(families)), openings=sha,
                cap=dev.CAP, new_games=2560, reused_games=2560, draws=arena.DRAWS, bootstrap_seed=arena.SEED)


def run(work):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    root = work / "v64/budget" / str(fit.depth.SEED)
    stop = lambda: geo.guard(work, root/"fresh")
    stop()
    control, donor, recipe, manifest = fit.inputs(work)
    fresh = fit.player(root/"fresh", control, donor, recipe)
    att = work / "v64/attention"
    path = att/"longer.json"
    previous = read(path)
    if (previous["source"] != heads.study.SCREEN or previous["study"] != digest(att/"study.json")
            or previous["code"] != digest(Path(heads.__file__))):
        raise ValueError("Different 10M results")
    twelve, wide = heads.checked(att, "long", control.row["shards"])
    heads.check_pair(control.row, twelve.row, "longer")
    roster = dict(six=control, twelve=twelve, fresh=fresh)
    costs = prices(roster, read(manifest)["shards"])
    for m, k in (("six", "reference"), ("twelve", "twelve")):
        trial = previous["trials"]["longer"]
        if (not roster[m].identity().items() <= trial["fits"][k].items()
                or costs["players"][m]["total"] != trial["costs"][k]["combined_s"]):
            raise ValueError("Mismatched weights or costs")
    models = dict(ordinary=rev2.load_model(fresh.weights), twelve=wide)
    panels = geo.evaluate_models(work, root, dict(ordinary=fresh, twelve=twelve), models,
                                 stop, anchor="ordinary")
    panels["fits"]["fresh"] = panels["fits"].pop("ordinary")
    if (panels["fits"]["twelve"] != previous["trials"]["longer"]["fits"]["twelve"]
            or panels["protocol"] != previous["trials"]["longer"]["protocol"]):
        raise ValueError("Replayed 10M checks differ")
    played = games(work, root, roster, wide, previous, stop)
    stop()
    return dict(role="development", primary="twelve-fresh", seed=fit.depth.SEED, source=digest(path),
                script=digest(Path(__file__)), costs=costs, incremental=read(root/"fresh/completed.json"),
                games=played, **panels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    work = p.parse_args().work.resolve()
    report = run(work)
    path = work / f"v64/budget/{fit.depth.SEED}/results.json"
    save(path, report)
    print(path, digest(path), flush=True)
