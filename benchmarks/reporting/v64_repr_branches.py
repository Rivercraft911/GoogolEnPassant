"""Compare frozen continuations after three different first moves in selected draws."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.v64_repr import guard
from benchmarks.data.v64_repr_branches import ARMS
from benchmarks.evaluation import rev2_matches as matches
from benchmarks.evaluation.v64_repr_branches import PIN, groups, verify
from benchmarks.evaluation.v64_repr_history import signature


def bounds(result, white):
    points = {"1-0":float(white), "0-1":float(not white), "1/2-1/2":.5, "*":None}[result]
    return (0., 1.) if points is None else (points, points)


def compare(rows):
    families = [r["family"] for r in rows]
    scores, outcomes = {}, {}
    for arm in ARMS:
        values = [bounds(r[arm]["result"], r["white"]) for r in rows]
        tally = Counter(values)
        scores[arm] = np.asarray(values)
        plies = [len(r[arm]["line"]) for r in rows]
        outcomes[arm] = dict(wins=tally[1.,1.], draws=tally[.5,.5], losses=tally[0.,0.],
                             unfinished=tally[0.,1.], points=scores[arm].mean(0).tolist(),
                             plies_including_intervention=sum(plies), median_plies=float(np.median(plies)),
                             endings=Counter(r[arm]["reason"] for r in rows))
    if outcomes["original"]["draws"] != len(rows):
        raise ValueError("Original lines should all draw")
    delta = scores["targeted"] - scores["matched"][:, ::-1]
    wins = sum((scores[k][:,0] == 1).astype(int) for k in ("targeted", "matched"))
    contrast = dict(mean=delta.mean(0).tolist(), higher=int((delta[:,0] > 0).sum()),
                    lower=int((delta[:,1] < 0).sum()), equal=int((delta == 0).all(1).sum()),
                    **matches.grouped_interval(delta, families))
    return dict(decisions=len(rows), control_also_high=sum(r["matched_high"] for r in rows),
                both_win=int((wins == 2).sum()), exactly_one_wins=int((wins == 1).sum()),
                arms=outcomes, targeted_minus_matched=contrast)


def reuse(jobs, games, arms):
    """Post hoc count of identical model inputs. Keep actual history in the referee."""
    seen, repeated, changed = {}, 0, 0
    for (rival, seed), entries in jobs.items():
        for entry, results in zip(entries, games[f"{rival}-{seed}"], strict=True):
            for arm in arms:
                board = entry[1].copy(stack=False)
                for ply, uci in enumerate(results[arm]["line"]):
                    if ply:  # The intervention itself never queried a policy.
                        key = (rival if ply % 2 else seed, signature(board))
                        if key in seen:
                            repeated += 1
                            changed += seen[key] != uci
                        else:
                            seen[key] = uci
                    board.push_uci(uci)
    return dict(policy_moves=len(seen)+repeated, unique=len(seen), repeats=repeated,
                changed_on_repeat=changed)


def speed(batches):
    totals = Counter()
    for sample in batches:
        totals.update(sample)
    moves = totals["book_moves"] + totals["rival_moves"]
    return dict(games=totals["games"], policy_moves=moves,
                policy_batches=totals["book_batches"] + totals["rival_batches"],
                book_policy_s=totals["book_policy_s"], rival_policy_s=totals["rival_policy_s"],
                referee_s=totals["referee_s"], play_s=totals["play_s"],
                play_moves_s=moves / totals["play_s"], verify_s=totals["verify_s"],
                check_first_s=totals["check_first_s"])


def report(work):
    guard(work)
    path = work / "v64/repr/branches"
    timing = matches.read(path / "timing-000.json")
    replay = matches.read(check(path / "games.json", timing["games"]))
    if timing["plan"] != PIN or replay["plan"] != PIN or timing["device"] != "cpu":
        raise ValueError("Unpinned replay")
    jobs = groups(work)
    expected = {f"{r}-{s}" for r,s in jobs}
    batches = timing["batches"]
    if expected != replay["games"].keys() or expected != batches.keys():
        raise ValueError("Different replay batches")
    paired = []
    for (rival, seed), entries in jobs.items():
        guard(work)
        name = f"{rival}-{seed}"
        results = replay["games"][name]
        verify(entries, results)
        steps = [len(record["line"])-1 for triple in results for record in triple.values()]
        clock = batches[name]
        if (sum(k//2 for k in steps) != clock["book_moves"]
                or sum((k+1)//2 for k in steps) != clock["rival_moves"]
                or len(steps) != clock["games"]):
            raise ValueError("Move timing or game count disagrees with replay")
        for (row, root, _, _, family), result in zip(entries, results, strict=True):
            paired.append(dict(white=root.turn, family=family, rival=rival,
                               matched_high=row["matched_high"], **result))
    by_rival = {}
    for rival in ("l1", "pawn"):
        data = compare([r for r in paired if r["rival"] == rival])
        data["timing"] = speed([v for k,v in batches.items() if k.startswith(rival+"-")])
        by_rival[rival] = data
    performance = speed(batches.values())
    performance.update(total_s=timing["total_s"], source_s=timing["source_s"],
                       load_models_s=timing["load_models_s"],
                       end_to_end_moves_s=performance["policy_moves"] / timing["total_s"])
    guard(work)
    repeat = dict(all_arms=reuse(jobs, replay["games"], ARMS),
                  alternatives=reuse(jobs, replay["games"], ("targeted", "matched")))
    if repeat["all_arms"]["policy_moves"] != performance["policy_moves"]:
        raise ValueError("Input count disagrees with policy timing")
    return dict(scope="Exploratory. Selected development draws only. No training.",
                **{k:timing[k] for k in ("plan", "games", "device", "max_batch", "mlx", "chess")},
                timing=performance, repeated_inputs=repeat, all=compare(paired), by_rival=by_rival)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work.resolve()
    result = report(work)
    matches.save(work / "v64/repr/v64-repr-branches.json", result)
    print(result["all"], result["timing"])
