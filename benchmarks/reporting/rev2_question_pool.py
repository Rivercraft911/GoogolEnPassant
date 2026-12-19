"""Pair all 384 opening starts in the three development suites, retaining shared families."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.data.rev2_cache import check
from benchmarks.data.rev2_sprint import SUITES
from benchmarks.data.rev2_suites import COUNT, key_at
from benchmarks.evaluation.rev2_matches import book, digest, grouped_interval, read, save
from benchmarks.training.rev2_question import BOOKS, SEEDS, contrasts
from benchmarks.training.rev2_study import opening_scores


def pool(values, groups):
    labels = ["parent_l1", *(f"{a}_{b}" for a in ("outcome", "imitate", "reverse") for b in ("parent", "l1"))]
    families = []
    for suite in BOOKS:
        if len(groups[suite]) != COUNT or set(values[suite]) != set(labels):
            raise ValueError("Different openings or comparison groups")
        families.extend(groups[suite])
    metrics, scores = {}, {}
    for label in labels:
        n = 1 if label == "parent_l1" else len(SEEDS)
        arrays = [values[suite][label] for suite in BOOKS]
        if any(v.shape != (n, COUNT, 2) or not np.isfinite(v).all() or (v[..., 0] > v[..., 1]).any()
               or (v < 0).any() or (v > 1).any() for v in arrays):
            raise ValueError("Expected complete paired bounds")
        a = scores[label] = np.concatenate(arrays, axis=1)
        metrics[label] = dict(bounds=a.mean((0, 1)).tolist(), games=n*len(families)*2,
                              grouped=grouped_interval(a.mean(0), families))
    return dict(starts=len(families), families=len(set(families)), scores=metrics, contrasts=contrasts(scores, families))


def run(work, source):
    root = work / "v63/question"
    selection = read(root / "selection.json")
    pack = read(check(root / "outcomes.json", source))
    if pack["source"] != digest(root/"selection.json"):
        raise ValueError("Different outcomes")
    manifest = work / "v61/suites"
    suites = read(check(manifest / "manifest.json", SUITES))["suites"]
    fits = []
    for seed in SEEDS:
        for arm in ("outcome", "imitate", "reverse"):
            path = root / f"updates/blunder-{arm}-{seed}/model.json"
            meta = read(path)
            if (meta["train_sha256"] != pack["sha256"] or meta["parent_sha256"] != selection["design"]["student_sha256"]
                    or meta["arm"] != arm or meta["seed"] != seed or meta["steps"] != (pack["retained"]+63)//64):
                raise ValueError("Different transfer data or schedule")
            check(path.with_suffix(".safetensors"), meta["weights_sha256"])
            keys = ("weights_sha256", "steps", "order", "rate", "batch", "optimizer", "precision")
            fits.append(dict(seed=seed, arm=arm, metadata=digest(path), **{k: meta[k] for k in keys}))
        if len({r["order"] for r in fits[-3:]}) != 1:
            raise ValueError("Unequal order")
    labels, groups, reports, refs = {}, {}, {}, {}
    for name in BOOKS:
        record = root / f"{name}.json"
        grade = read(record)
        if (grade["source"] != source or grade["suite"] != suites[name]["sha256"]
                or grade["seeds"] != list(SEEDS)):
            raise ValueError("Different suite or fitted players")
        lines = book(check(manifest / f"{name}.json", grade["suite"]))
        groups[name] = [key_at(line, 4) for line in lines]
        folder = root / "matches" / name
        labels[name] = {}
        for key, row in grade["scores"].items():
            runs = range(1 if key == "parent_l1" else len(SEEDS))
            paths = [folder / f"{key}-{i}" for i in runs]
            result = read(check(folder / key / "summary.json", row["summary"]))
            if (result["openings_sha256"] != grade["suite"] or result["observed_score_bounds"] != row["bounds"]
                    or result["grouped"] != row["grouped"] or result["incomplete"] != row["incomplete"]
                    or result["games"] != 2*COUNT*len(paths)):
                raise ValueError("Changed game report")
            for path, game in zip(paths, result["by_run"], strict=True):
                check(path/"summary.json", game["summary_sha256"])
            row.update({k: result[k] for k in ("wins", "draws", "losses", "games")})
            a = labels[name][key] = opening_scores(paths, result)
            np.testing.assert_allclose(a.mean(1), row["by_seed"], rtol=0, atol=1e-10)
        reports[name], refs[name] = grade, digest(record)
    combined = pool(labels, groups)
    return dict(code=digest(Path(__file__)), contract=selection["design"]["contract"], source=source,
                retained=pack["retained"], parent=selection["design"]["student_sha256"], fits=fits,
                reports=refs, suites=reports, games=sum(m["games"] for m in combined["scores"].values()),
                pooled=combined)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    result = run(args.work, args.source)
    save(args.work/"v63/question/pooled.json", result)
    print(result["games"], result["pooled"]["families"], flush=True)


if __name__ == "__main__":
    main()
