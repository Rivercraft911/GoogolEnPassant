# Does Book gain more from additional training than Blunder?

**Primary comparison.** Measure how much Book's direct score against Blunder changes from 1M to 10M positions. A positive lower 95% bound for that change supports a growing advantage over this schedule. A lead at 10M alone establishes only which player is stronger there.

This is a development study set up after the [independent matches](../results/rev2-confirmation.md). The [plan](../../benchmarks/results/v63-size-plan.json) fixes the 18 existing snapshots, two opening sets and the [evaluation code](../../benchmarks/reporting/rev2_size.py) before these head-to-head games. It adds no optimizer updates.

## Compare the same milestones

* Use ordinary Echo, two shared passes, 80% L1-long and 20% archive move probabilities. Each size saw the same 1M, 5M and 10M prefixes once. The checkpoints come from a single 10M schedule. Each pair receives the same number of updates and sees the same shards. Initialization, within-shard order and hardware differ. Book trained on B200 and Blunder on Apple silicon.
* Pair Book seeds 6221, 6222, 6223 with Blunder seeds 6211, 6212, 6213 respectively. Use the same pairs at every checkpoint. Book has 982,214 weights and Blunder 469,142. Each player chooses its highest-scoring legal move in one forward pass on CPU.
* Play both colors on the 320 distinct four-ply families in the expanded development book. This gives 1,920 games per checkpoint. A win scores one, a draw half, and an unfinished game after 320 plies contributes a range of zero to one.
* To see whether the difference extends to a fixed opponent, play both models against released Pawn on the 96-start final development book (50 four-ply families). Each of the six groups gets 576 games. The full study uses **9,216 games**.
* Subtract the two scores within the same opening and seed slot. For Pawn, also compare the two sizes' improvements over time. Average across slots and colors before resampling opening families 20,000 times. Carry the worst and best possible capped-game results through the subtraction. Intervals describe opening variation for these checkpoints.
* Recheck all 18 models on the same [development panels](rev2-play.md). For each metric, compare sizes at each checkpoint and the difference between their gains from 1M to 10M. Resample cases with all seeds and milestones together. These comparisons and the changes involving 5M are descriptive.

The experiment measures playing strength at equal visits. It cannot separate model size from backend and seed choices or distinguish more updates from new data. The [replay experiment](rev2-scaling.md#a-local-test-of-the-value-of-fresh-examples) isolates the fresh data question for Blunder. Neither study estimates Holy Hell's ceiling.

## Reproduce locally

Use the [confirmation setup](rev2-confirmation.md#preview-the-decision) with both reports complete and the original contract digest in `PIN`.

```sh
size_check() {
  "$P" -B -m benchmarks.reporting.rev2_size "$@" \
    --work "$W" --contract "$F/contract.json" --contract-sha256 "$PIN"
}
size_check plan
SIZE_PLAN="ae19a0d8b6ea78211b170e8788ac26e0129840f556e589e1114526d84fdcbb2d"
size_check games --plan-sha256 "$SIZE_PLAN"
size_check panels --plan-sha256 "$SIZE_PLAN"
```

The plan command must reproduce the digest above. The other stages check the plan and reuse verified results on the SSD under `v63/size`. A `STOP` file there halts work between matches or players.
