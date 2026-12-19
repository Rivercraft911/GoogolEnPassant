# Does Book gain more from additional training than Blunder?

[Results from 9,216 games](../results/rev2-size.md)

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

## Public puzzle breakdown

The [difficulty report](../../benchmarks/reporting/rev2_difficulty.py) uses the per-case solutions recorded by the 18 panel runs above, plus the [V23 references](../results/sub-million.md#who-leads-on-puzzles). Verify the puzzle CSV, both reference arrays and all checkpoint identities and case records. Group by the number of decisions the solver must get right. Separately use the established 1600+ and 2000+ puzzle rating groups. Pair the three fits by case and resample puzzles 20,000 times. The subsets are descriptive and share cases. There is no correction for multiple comparisons.

```sh
"$P" -B -m benchmarks.reporting.rev2_difficulty --work "$W" \
  --panels-sha256 "de61b49fee1d30e72ede13458e2d4a20113e32817e4acb11538fca41c9f072a9"
```

The digest above pins the original panel file, including timing. When repeating from scratch, use the digest printed by the new panel run.

## Do gains extend to unseen positions?

[Results on three matched samples](../results/rev2-size.md#did-either-player-improve-on-positions-it-never-saw)

After seeing the head-to-head results we added a [separate diagnostic](../../benchmarks/reporting/rev2_generalization.py) of how closely each player fits the move probabilities it trains on. This descriptive check also uses the three [Blunder replay players](rev2-scaling.md#a-local-test-of-the-value-of-fresh-examples).

| Sample in archive order | Rows | At 5M | At 10M fresh | At 10M replay |
| --- | ---: | ---: | ---: | ---: |
| 4M to 5M | 8,192 | Seen once | Seen once | Seen twice |
| 9M to 10M | 8,192 | Unseen | Seen once | Unseen |
| 10M to 11M | 8,192 | Unseen | Unseen | Unseen |

Use the V27 order of the confirmation fits. Draw 4,096 rows without replacement from each half-million block using seed 625321 and the block index. Check four orientations of each placement against all 10M rows. For training samples require exactly one occurrence in the intended block. For the unseen sample require none. Take replacements from the same block in a fixed random order. The last sample is unseen by these students. The teacher's training history is unknown, and a longer release comparison can use these rows.

Recompute the 80% L1-long and 20% archive target on CPU. For each board calculate the Kullback–Leibler divergence in nats from the target to the student's policy over legal moves. Lower values mean a closer fit. Compare the drop from 5M to 10M on newly seen boards with the drop on unseen boards, pairing snapshots on each board and resampling the two board sets separately. For Blunder, also subtract the fresh model's divergence from the replay model's on the same boards. Positive values there favor fresh positions.

The estimates average all three seeds before 20,000 board resamples. Nearby archive ranges may differ in difficulty. This measures generalization to a training target. Game strength and improvements beyond L1-long require separate matches.

```sh
"$P" -B -m benchmarks.reporting.rev2_generalization --work "$W" \
  --contract "$F/contract.json" --contract-sha256 "$PIN" --plan-sha256 "$SIZE_PLAN"
```

## Compare all three sizes after a short schedule

[Results at 1M and comparison with 10M Book](../results/rev2-size.md#three-sizes-after-a-full-1m-schedule)

The [Holy Hell trial](rev2-release-budget.md#holy-hell-at-1m) ends at 1M. The 1M checkpoints above still have nine tenths of their training ahead of them. For a direct test of the 9,882,134-weight player, [train separate small controls](../../benchmarks/training/rev2_short.py) that also end at 1M. This exploratory [plan](../../benchmarks/results/v63-short-plan.json) was fixed after the Book and Blunder game study and before fitting the three short models.

Use the same 1M positions, 80% L1-long blend, Metal backend, seed 6231, two shuffles of 500K rows each, 256 warmup steps and 1,954 total Muon updates. Compare the three models at equal visits. Larger networks take more compute per visit. The same random seed gives different initial tensors across shapes.

* Play each pair on 320 development openings with colors reversed, 640 games per pair. Use the full 10,000 public puzzles and the 256 won and 256 drawn development endings.
* Compare each model to Pawn on 96 starts. On these same starts, play all three 10M Book fits against 1M Holy Hell. This checks whether additional training on a smaller model can close the gap. Device, seed and training horizon all change in this last comparison.
* All 3,072 games use a 320-ply limit and the same four-ply family intervals as above. There is only one seed at 1M. This study can identify a strong short-run model but cannot establish how the strength difference will change with more training.

Use the same `W`, `P`, `F` and `PIN` as above. Complete both `holy-fit` arms in the release experiment before grading. The second command below fits Blunder and Book only. The third uses CPU.

```sh
short_trial() {
  "$P" -B -m benchmarks.training.rev2_short "$@" \
    --work "$W" --contract "$F/contract.json" --contract-sha256 "$PIN"
}
short_trial plan
SHORT_PLAN="fb6e08d5e9e6d95bdab0286b00e2bbdc7bdff495b3640c4d6eb010dc4d1bbe97"
short_trial fit --plan-sha256 "$SHORT_PLAN"
short_trial grade --plan-sha256 "$SHORT_PLAN"
```
