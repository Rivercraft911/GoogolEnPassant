# Additional finished points from the same Book trajectory

The [main scale comparison](v64-local.md) remains 10M, 30M and 60M. Before the first 1.5M state, we added a cheap way to improve calibration at low budgets. Preserve early states while they still exist. Forked runs are optional development checks and do not select or change the main series.

| Diagnostic schedule | Donor schedule | Copy at | Remaining visits |
| --- | --- | --- | --- |
| 2M | 10M | 1.5M | 0.5M |
| 4M | 10M | 3M | 1M |
| 8M | 10M | 6M | 2M |
| 20M | 30M | 15M | 5M |
| 40M | 60M | 30M | 10M |

The first three points cost 3.5M additional visits on already labeled data. Each copy keeps both optimizers and all master tensors from the common plateau. Verify the recorded order, seed, learning rates, source manifest, donor state and random stream before training the last quarter at the shorter schedule's own learning rate. Keep all files outside the donor folders. An unfinished plateau checkpoint is never a finished point. Leave the main models and sealed evaluation unchanged.

**Primary readout.** Use the same V59 development KL on 8,192 decisions as in the main study. The early 2M, 4M and 8M points permit one prospective comparison of a zero-floor power law, a fitted nonnegative floor and the frozen V63 projections. Fit only the early points before evaluating the larger budgets. A free floor from three points can be unstable. Report cases where the floor is inadmissible. Treat all these points as one correlated trajectory. Openings and lines are supplemental. No rating conversion.

Only run optional cooldowns after checking time and laptop power. Prefer the three smallest. The 20M and 40M states can be saved without training them. They are useful as intermediate checks if the earlier evidence and remaining budget warrant it.

## Optional 20M and 40M checks

First publish the [10M, 30M and 60M forecasts](v64-refit.md) without these results. Use the original mean KL as the primary measure. Each fit also plays 192 games per fixed rival, with both colors on the same development starts, and takes the same puzzle and ending tests. Preserve bounds for unfinished games. A forecast of 20M using a measured 30M player is an interpolation. The 10M fit predicts both 20M and 40M beyond its largest observation. Keep those cases distinct.

After finishing one of the optional cooldowns, use the [CPU evaluator](../../benchmarks/reporting/v64_intermediate.py) with the [local environment](v64-local.md#local-reproduction) and its exact budget.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_intermediate --work "$W" --budget 20
V64_MIDDLE_WORK="$W" V64_MIDDLE_BUDGET=20 nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_intermediate
```

## Reproduce

Use the shell setup for the [main fits](v64-local.md). While the donor's progress file ends at the specified split, copy the corresponding rotating state on the SSD. The following example uses the 10M donor at exactly three saved blocks. It takes no optimizer steps and does not modify the source.

```sh
"$P" -B -m benchmarks.training.v64_forks --work "$W" --budget 2
```

The [completion runner](../../benchmarks/training/v64_cooldown.py) requires the donor to finish and the Metal lock to be free. For each budget, it projects the cursor onto the shorter schedule only after matching the complete donor history through the split and both learning-rate vectors. The original trainer reloads the exact parameters, optimizer and random key, then completes the remaining blocks. The donor and fork receipts stay beside the shorter fit. The training time in the model metadata includes inherited work. Use `finished.json` for incremental time and row count.

```sh
for budget in 2 4 8
do
  caffeinate -i nice -n 9 "$P" -Bu -m benchmarks.training.v64_cooldown \
    --work "$W" --budget "$budget" || break
done
```

The CPU test fits a tiny from-scratch model at both lengths and compares the copied branch to an uninterrupted short run. It checks every block's tensor hash and final evaluation, then verifies that the donor's original state and cursor did not change.

## Freeze predictions

Run this on the CPU after all three early schedules have finished. It reads the 10M donor's receipts for provenance. It does not score that player. The separate 10M, 30M and 60M measurements should follow the publication of this file.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_early --work "$W"
```

Report the mean board-level KL against the 80/20 targets in nats. For an error of the form `F + A D^(-a)`, with D in millions of fresh rows, fit the following two hypotheses.

1. With F fixed to zero, regress log error on log D at 2M, 4M and 8M. The fitted error at 4M is the geometric mean of the three observed errors. The exponent is half the base-two log ratio of the 2M and 8M errors.
2. With a free floor, the ratio r of the second to the first absolute improvement must lie strictly between zero and one. For a decreasing sequence x, y, z, the implied floor is `z - (y-z) r/(1-r)`. Reject negative floors. The exponent is `-log2(r)`.

Report an unavailable fit when the three losses do not decrease. Resample the same 8,192 board indices across all three observations in 4,096 bootstrap draws. Report the number of invalid fits and the central 95% of admissible estimates only when at least 100 are valid. Those ranges reflect panel variation conditional on one seed, the model form and admissibility. The original [V63 hypotheses](../results/rev2-laws.md) remain fixed. Compare all applicable predictions by absolute error at each larger point. Treat 180M as extrapolation.

## Predict match scores before playing the 10M games

The 2M, 4M and 8M cooldowns give three finished players at the cost of 3.5M extra training visits. Use those players to predict game performance before the new 10M player starts its first development match. This secondary check was specified after the 2M and 4M training runs and the 10M archive results, before any new game or V59 KL observations. It leaves the [main comparisons](v64-evaluation.md) unchanged.

Each early player faces Pawn and L1-long from the same 96 unsealed starts in both colors. Include the 8M vs 2M and 8M vs 4M direct matches as descriptive checks. That gives 1,536 games. Use their saved UCI histories for the matched 2M speed comparison. Keep the old V63 predictions unchanged.

Fit the following forecasts separately for each rival at 10M, 30M and 60M. Compare absolute errors in score points. The same starts, rivals and training seed repeat throughout.

* Keep the observed 8M score flat.
* Fit log odds of match score against log training positions by least squares at the three early budgets.
* Fit log odds of score against observed policy KL at the three budgets. Substitute each available frozen KL projection. Skip the regression if all three KL values are identical.

Report draws as half points. For capped games keep score bounds of zero and one and propagate them using the signs of the regression coefficients. For the log-odds fits only, add half a point to each side before calculating log odds to avoid undefined values on resampled data. Do not force a positive or negative trend. Resample the same 50 opening families across budgets in 4,096 draws. Preserve all starts in each family, including both colors. Treat each KL curve as fixed in this game bootstrap. The resulting intervals measure variation in the forecast with opening selection. They omit new training seeds, model misspecification, and noise in future games. Use no rating conversion and make no release claim.

Run after the early loss report and before the 10M games. No sealed positions enter this analysis.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_early_games --work "$W"
```
