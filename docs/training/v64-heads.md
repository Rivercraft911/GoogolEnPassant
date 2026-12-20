# Does Book benefit from more attention heads?

The first [2M architecture comparison](v64-shapes.md) cut the number of heads from six to three at width 144. Its policy KL rose from 0.27341 to 0.29814. At width 128 the four-head fit reached 0.29775. The two fastest designs also lost substantial puzzle accuracy. The question for this follow-up is whether the loss at 128 channels comes mainly from the smaller number of heads and whether the 144-channel model can improve further.

## Matched changes

This is an exploratory follow-up chosen after seeing the original 2M diagnostics. Fit each new model on the identical 2M labels and permutations, using seed 6411, two traversals of four shared blocks, BF16, batched Muon and the same Metal bias gradient. Compare 3,908 updates with the same warmup, decay, value loss and policy blend. Use the original five-model study as a read-only reference. All players choose moves in one greedy network call. No new teacher data, reserved games or search.

| Width | Feed-forward units | Heads | Channels per head | Parameters | Comparison |
| ---: | ---: | ---: | ---: | ---: | --- |
| 144 | 304 | 6 | 24 | 982,214 | Existing accelerated Book |
| 144 | 304 | 9 | 16 | 990,070 | Primary, against six heads |
| 128 | 384 | 4 | 32 | 965,430 | Existing narrow model |
| 128 | 384 | 8 | 16 | 975,862 | Against four heads and accelerated Book |
| 144 | 304 | 12 | 12 | 997,958 | Conditional extension |

The two planned fits both use 16 channels per head. Increasing the number of heads also changes the size of the positional and sightline biases and the per-head projections. Initial tensors can differ even at equal seed. Interpret this as a change in the attention configuration. Only try the twelve-head extension if nine heads reduce policy KL by at least 1% relative to six heads on the 8,192 V59 boards, with time and local power remaining. Compare the extension with six heads as well.

## Evidence

Report the paired policy error and 95% interval, complete puzzles, win conversion and draw defense. Each new model plays 192 games against accelerated Book and each fixed rival. Also play width 128 with eight heads against the existing four-head version. Pair all changes on the same boards and 50 opening families. Compare full training times and charge the original label generation once when estimating standalone cost. Keep these observations separate from the interleaved short timings.

Lower error at matched data would support a longer trial. Look separately for improvements in play and in error per unit of compute. The [promotion criteria](v64-local.md#decision) apply without modification. A favorable result on these familiar starts only suggests what to test next.

## Training

Use the [SSD environment](v64-local.md#local-reproduction) with the [five original fits](../results/v64-geometry.md) present. The [trainer](../../benchmarks/training/v64_heads.py) checks their study receipt and uses the four original training blocks. It saves the full optimizer and random state after each block under `$W/v64/heads/6411`. A file named `STOP` in that directory interrupts this comparison. Rerun the same command after removing it to continue. Only one GPU job should be active at a time.

```sh
"$P" -B -m unittest tests.training.test_v64_heads tests.training.test_v64_geometry
caffeinate -i nice -n 9 "$P" -Bu -m benchmarks.training.v64_heads --work "$W" --execute
```

The optional `--extension` flag replaces both fits with the twelve-head model. It checks the primary report against the saved weights, original study and evaluation protocol and enforces the 1% threshold before training.

## Evaluation

The [report](../../benchmarks/reporting/v64_heads.py) replays 960 existing control games and adds 1,344 games for the two new fits. The first report is `primary.json`. After training the optional player, pass `--extension` to the reporting command for `extended.json`. This adds 576 games and rechecks all earlier results. The test below reruns completed comparisons against the original reports.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_heads --work "$W"
V64_HEADS_WORK="$W" nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_heads
```
