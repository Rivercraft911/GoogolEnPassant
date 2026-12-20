# How much does Book need fresh data?

The first [Blunder replay comparison](../results/rev2-scaling.md) found a small puzzle advantage for fresh training at 10M visits. It left the game difference uncertain. The new Book results change both the number of updates and the number of distinct training positions. Before purchasing a much larger label set, test how much strength remains when those quantities differ by a factor of three.

## Matched local pilot

Use the [previously specified 30M visits](rev2-scaling.md#prepare-the-30m-comparison-on-the-ssd). This exploratory comparison uses the audited V64 selection and its existing seed 6411. The earlier proposal used a new seed. We chose the existing trajectory because we retained the complete optimizer state at 10M and can test the question with 20M additional visits and zero new labels. The 10M checkpoint is partway through the 30M schedule. The [finished 10M player](../results/v64.md) has a different learning rate history and cannot start this test.

| Training visits | Fresh Book | Replay Book |
| --- | --- | --- |
| 0 to 10M | First 20 blocks | Same optimizer state at step 19,540 |
| 10M to 20M | Blocks 21 to 40 | First 20 blocks again |
| 20M to 30M | Blocks 41 to 60 | First 20 blocks again |

Keep the original order of blocks in each pass. Permute rows by visit index as in the original player. Verify every permutation against the 30M curve. Use 58,620 updates, batch 512 with one final 288 per block, 256 steps of warmup and the same final-quarter decay. Restore all weights, optimizer state, counters and random stream. The ordinary 982,214-parameter Book uses two traversals, one forward call, no search and the 80/20 blend. Changing the number of data passes leaves the network depth fixed.

## Decision before training

The primary measurement is replay's direct score against fresh Book over the [additional 320 opening families](../results/v64-suites.md). Repeat the comparison separately on the original 96 development starts. In both sets play each checkpoint against Pawn and L1-long. Count draws as half and allow unfinished games to score between zero and one. Pair both colors and resample whole four-ply families. Report policy KL, complete public puzzles, win conversion and draw defense on the original panels. Leave the reserved tests sealed.

We will consider a cheaper data schedule for confirmation only if the 95% lower bound for replay clears 47% in the primary direct match, and the lower bounds for the paired puzzle and ending changes clear the existing thresholds of −1 and −2 percentage points. This is a cost screen allowing up to three points of match loss. A claim of improved play still requires the [original promotion criteria](v64-local.md#decision). If inconclusive, prefer fresh positions when affordable. A result that changes the choice needs independent confirmation before any change to large-scale pretraining.

Report distinct compressed bytes, preparation time for each distinct label block once and training time including all visits. Training ran under different power conditions. Separate measured time from a cost estimate with a common update rate. Replay still reads 60 blocks during training. Do not use this point to fit the fresh-data curve.

## Reproduce the training

Use the [local shell setup](v64-local.md#local-reproduction) and [retained block 20](v64-merge.md) from the completed 30M fit. The [runner](../../benchmarks/training/v64_replay.py) checks that all 60 permutations match the previous plan and that the optimizer state matches the recorded training history. It writes to `$W/v64/replay/6411`. Use a `STOP` file there to interrupt this job. Restart with the same command after clearing it.

```sh
"$P" -B -m unittest tests.training.test_v64_growth
caffeinate -i nice -n 9 "$P" -Bu -m benchmarks.training.v64_replay --work "$W" --execute
```

## Evaluation

The [comparison](../../benchmarks/reporting/v64_replay.py) uses the same two sets of starts as the [30M results](../results/v64-suites.md). Of 4,160 games in the report, 1,664 previously verified games involve the fresh control against the fixed rivals. The common-rate estimate uses measured throughput over the final 7.5M visits of the fresh run at normal priority. Add preparation seconds for distinct blocks, excluding verification and file transfer.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_replay --work "$W"
V64_REPLAY_WORK="$W" nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_replay
```
