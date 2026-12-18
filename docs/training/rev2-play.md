# Replaying the V63 development games

Use the [hybrid checkout and external drive](rev2-hybrid.md#offline-reproduction) and the model directories from the [training plan](rev2-live.md). These commands use CPU evaluation and no paid services. Run them from the checkout. Use a new results directory to recompute the games, or keep the original directory to verify and resume saved blocks. Maintain the same opening files, weights, sidecars and model paths within a run.

```sh
export PYTHONPATH="$PWD/src:$PWD" TMPDIR="$PWD/../work/tmp"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
W=../work
V=$W/v63
P=$W/.venv/bin/python
mkdir -p "$V/check" "$V/plans"

play_development() {
    local tag="$1" book="$2"
    shift 2
    "$P" -B -m benchmarks.evaluation.rev2_league --work "$W" \
        --arms "$V/plans/$tag-arms.json" --control echo --book "$book" \
        --out "$V/league/$tag-$book" "$@"
}

record_development() {
    local tag="$1" book="$2"
    shift 2
    "$P" -B -m benchmarks.reporting.rev2_selection --work "$W" \
        --arms "$V/plans/$tag-arms.json" --control echo --book "$book" \
        --results "$V/league/$tag-$book" --out "$V/check/v63-$tag-$book.json" "$@"
}

check_development() {
    "$P" -B - "$W" "$1" <<'PY'
from pathlib import Path
import sys
from benchmarks.evaluation.rev2_dev_checks import run
from benchmarks.evaluation.rev2_matches import read

w, tag = Path(sys.argv[1]).resolve(), sys.argv[2]
v = w / "v63"
arms = read(v / "plans" / (tag + "-arms.json"))
ref = list(map(Path, arms.pop("echo")))
for key, paths in arms.items():
    run(w, list(map(Path, paths)), ref, v / "dev-results" / f"{tag}-{key}", v / "dev-cache")
PY
}
```

### Blunder at 5M

The job matrix names each fit with its arm and seed. Build rosters for the 1M and 3M snapshots and the final players. The extra book uses only the four leaders.

```sh
"$P" -B - "$V" <<'PY'
from pathlib import Path
import sys
from benchmarks.evaluation.rev2_matches import read, save

v = Path(sys.argv[1]).resolve()
plans = v / "plans"
jobs = read(plans / "sweep100-l1.json")
for mark in (1, 3, 0):
    players = {}
    for name in jobs:
        root = v / "fleet-sweep/models" / name
        path = root / f"at-{mark * 1000000}" if mark else root
        players.setdefault(name.rsplit("-", 1)[0], []).append(str(path))
    suffix = f"-{mark}m" if mark else ""
    save(plans / f"sweep{suffix}-arms.json", players)
save(plans / "top-arms.json", {k: players[k] for k in ("echo", "depth_mix", "registers", "pure")})
PY
for tag in sweep-1m sweep-3m
do
    play_development "$tag" screen --stage primary
    record_development "$tag" screen --stages primary
done
play_development sweep screen --stockfish --pair fade constant \
    --pair feedback archive --pair reinject archive --pair depth_mix archive \
    --pair endpoints archive --pair registers archive --pair pure archive \
    --pair constant archive --pair fade archive
check_development sweep
record_development sweep screen --panel-prefix sweep
play_development top extra --pair registers depth_mix --pair depth_mix pure
record_development top extra --stages primary rivals
```

The [5M results](../results/rev2-sweep.md) also include the [V27 games and latency comparison](rev2-cost-checks.md#independent-5m-leaders) and a paired development check of depth mixing against archive training. For that check, supply the two depth directories to `rev2_dev_checks --candidate` and the two archive directories to `--reference` in the same seed order.

### Checking a loss or architecture

For the regret studies, use `regret-l1` or `regret-bt4` with `screen` and `--stockfish --pair regret regret_shuffled`. The three keys are `echo`, `regret` and `regret_shuffled`. For the two-size 10M comparison, use `short-blunder` and `short-book` with `final` and `--stockfish --pair "$CHALLENGER" archive`. The roster always maps each arm to its two absolute model directories in ascending seed order. The archive has the same training budget as the challenger. Match the [training schedule](rev2-live.md#choosing-a-common-recipe-at-10m) before running these commands.

```sh
for tag in short-blunder short-book
do
    play_development "$tag" final --stockfish --pair "$CHALLENGER" archive
    check_development "$tag"
    record_development "$tag" final --panel-prefix "$tag"
done
"$P" -B -m benchmarks.reporting.rev2_replication --work "$W" --reports "$V/check" \
    --challenger "$CHALLENGER" --out "$V/check/replication.json"
```

Intermediate snapshots use the same roster format and the `--stage primary` and `--stages primary` options above. Keep the original 10M schedule. Neither a development match nor its confidence interval enters the [sealed grade](rev2-confirmation.md).

### Is the archive player catching up?

We added this diagnostic after seeing Book score 69.01% against the archive at 5M and 61.98% at 10M. Both sides of that comparison changed. Check all three recipes at both sizes on the same 96 development starts. First play each final player against its own 5M snapshot from the same run. Then compare the two checkpoints against the same released Pawn and L1-long players. Pair changes by seed, color and opening, and resample four-ply families. These games help interpret the learning curves. Keep them out of model selection and the sealed grade.

Run after the 10M matches and the intermediate primary games. Use the same three names in both rosters. The [growth check](../../benchmarks/reporting/rev2_growth.py) verifies that each snapshot comes from the final player's training curve and uses the recorded seeds. The reporting stage also checks the individual game blocks before comparing the two budgets.

```sh
for size in book blunder
do
    play_development "short-$size-5m" final --stage rivals
    for stage in direct report
    do
        "$P" -B -m benchmarks.reporting.rev2_growth --work "$W" --size "$size" \
            --out "$V/growth-$size" --stage "$stage"
    done
done
```
