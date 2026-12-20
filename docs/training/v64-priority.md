# Where does another five million visits help?

Can we identify the positions on which performance will improve most? This is a diagnostic using **existing** results. It cannot establish that training on those positions would cause the improvement. A learnable tactic may depend on having seen many easy examples first.

Use all 8,192 familiar V59 boards and the saved predictions from the [size comparison](rev2-size.md). Each size has three training seeds evaluated at 1M, 5M and 10M. The 1M and 5M observations are intermediate checkpoints of the same training run. The main metric here is the change in archive cross-entropy between 5M and 10M in nats, positive for improvement. Also check the change in hits on an archive-best move. These archive measures differ from the blend used for training. None of the V59 positions can enter training.

## Screening rules

For each seed, use only the other two seeds to rank boards. Compare the top half of each group of boards with similar material counts to random selection within that group. Count both kings in piece totals. Use four groups of at most seven pieces, eight to fifteen, sixteen to twenty-three and at least twenty-four. Split a tied score fractionally so each rule selects exactly half of every group in expectation. Apply the rules separately to Book and Blunder.

1. The primary rule prioritizes boards with the largest reduction in archive loss from 1M to 5M in the other two seeds.
2. A competing rule selects the largest remaining errors at 5M in the other two seeds. Subtract the entropy of the archive target to avoid prioritizing uncertainty inherent in that label.
3. Cheap alternatives rank by legal move count and by number of scored moves in the archive. Neither needs neural network inference. Include a uniform control.

Average the three paired gains per board before resampling 8,192 boards together. Use 4,096 draws and seed 641145. Report the difference from a uniform half of the same boards in mean gain per selected board. Report the fraction of total improvement only when the full set improves. That fraction can exceed one if the other half regresses. The intervals describe these checkpoints on this development panel. The three cross-seed rankings overlap.

Consider a training pilot only for a rule that captures at least 65% of the total loss reduction in both sizes, has a positive lower 95% bound on its excess reduction for each size and has no lower average hit gain than the uniform sample in either size. This is an engineering screen across related metrics and models. A pilot must include the cost of ranking, retain a random stream and compare fresh equal-cost runs before any speed claim.

[Selective backpropagation](https://arxiv.org/abs/1910.00762) and [reducible holdout loss](https://proceedings.mlr.press/v162/mindermann22a.html) motivate the comparison of hard cases with cases where errors can fall. Our proxy uses observed gains in peer chess models. It does not implement either paper's full algorithm.

## Reproduce

The [analysis](../../benchmarks/reporting/v64_priority.py) verifies the digests of the historical measurements, combines aligned per-board records and runs without fitting or loading any network.

```sh
export PYTHONPATH="$PWD/src:$PWD"
W="$PWD/../work"
export TMPDIR="$W/tmp" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskpolicy -b "$W/.venv/bin/python" -B -W error -m benchmarks.reporting.v64_priority --work "$W"
```

See the [results](../results/v64-priority.md) and the machine-readable report at `work/v64/priority/report.json`.

## Cheaper ranking before any training pilot

The peer progress rule passed the diagnostic. A production filter cannot require four large forward passes for every candidate. Try to predict 1M to 5M progress from labels alone. Keep this exploratory check separate from pilot training.

* Use 16,384 uniformly sampled rows from zero-based block 17 of the revised training archive. Fix seed 641146. Exclude prior training placements in all four recorded orientations. The targets are observed drops in archive cross-entropy for Blunder seed 6211 between the original 1M and 5M checkpoints. These one-time inference costs count toward ranking cost.
* Fit ridge regression on counts, archive scores and entropy. A second fit adds the existing L1-long policy's probabilities, entropy and agreement with the archive. Include pairwise terms. Standardize features, discard constants and use penalty 0.01 times the number of rows. No evaluation positions or results enter the fit. Do not tune on the panel.
* Evaluate each ranking on the same 8,192 V59 boards using the prior top-half rule, all three seeds and the same two outcome channels. The primary outcome is Book. Require the same screen in both sizes. Report the separate result excluding seed 6211 in Blunder. A rule passing only with teacher labels can save student effort only after paying for the labels. The earlier V59 analysis motivated this follow-up, so improvements here are exploratory.

The [sampler](../../benchmarks/data/v64_priority.py) checks original training membership against the sorted four-orientation index from the [correction study](v64-corrections.md). It uses only the original Blunder snapshots and the fresh training block when making targets. The V59 teacher is evaluated separately. The [ranker](../../benchmarks/reporting/v64_rank.py) uses no evaluation data to fit or standardize its predictors. The archive features are number of pieces, legal moves and scored moves, archive entropy and the five highest archive scores. The mixed model adds the teacher entropy, its five highest probabilities, mass on scored moves and archive-best moves, the policy dot product and archive cross-entropy under the teacher. The model includes each product, including squares, once.

```sh
taskpolicy -b "$W/.venv/bin/python" -Bu -m benchmarks.data.v64_priority --work "$W"
taskpolicy -b "$W/.venv/bin/python" -Bu -W error -m benchmarks.reporting.v64_rank --work "$W"
```

## Transfer a single Blunder trajectory

After the two inexpensive predictors fell short, check the intermediate cost of evaluating exactly **one** Blunder at 1M and 5M before paying for any teacher calls. Use the identical within-material top-half rule. Compare each of the three Blunder seeds against all three Book seeds and both remaining Blunder seeds. Average all nine cross-size pairings and all six distinct within-size pairings by board before resampling. Give every source seed equal weight, report each separately and apply the previous 65% rule to the two pooled estimates. Do not select the best of the three seeds. Treat this as a follow-up on the same panel.

Only profile a two-snapshot filter if it clears the screen. A rule dropping half the input must score the entire pool faster than twice the nominal end-to-end rate of labeling and training. Even that threshold assumes no quality loss, so passing only justifies an intervention test. Explicitly charge both snapshot evaluations to the selection cost.

Run the [transfer analysis](../../benchmarks/reporting/v64_transfer.py) using the same environment. The [output](../../benchmarks/results/v64-transfer.json) lists each ordered pair of seeds used in the pooled estimates.

```sh
taskpolicy -b "$W/.venv/bin/python" -Bu -W error -m benchmarks.reporting.v64_transfer --work "$W"
```
