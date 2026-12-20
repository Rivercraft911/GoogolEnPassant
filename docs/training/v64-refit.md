# Updating Book's forecasts as data arrive

The [first estimates](../results/v64-laws.md) used 2M, 4M and 8M. Three points can exactly determine a three-parameter curve. We want to see how much the estimates change with each additional measurement and whether they predict games. This protocol was written after measuring 10M and before training the new portion of the 30M player.

## Measurements and order

Use only the original 982,214-parameter Book, seed 6411, two traversals per network call and one greedy call per move. Include all the finished schedules in the [local protocol](v64-local.md) through a given cutoff, including the three early schedules. Freeze each report before scoring the next budget. Keep the V63 estimates and the original early fits separate. No experimental player contributes to a forecast.

| Observations available | Next prospective test | Other projections |
| --- | --- | --- |
| 2M, 4M, 8M, 10M | 30M | 20M, 40M, 60M, 180M |
| Add 30M | 60M | 20M, 40M, 180M |
| Add 60M | None scheduled | 20M, 40M, 180M |

If the 20M and 40M fits run, reserve them for checks of interpolation and extrapolation. Keep the 180M numbers explicitly hypothetical. Report signed and absolute errors at 30M and 60M for all eligible earlier forecasts. Use the last observed error and opponent score as simple baselines.

## Fitting the policy error

Use the mean KL in nats on the same 8,192 V59 boards against the 80% L1-long and 20% archive target. Recompute and check the per-board data against the published means. Fit

```text
KL(D) = floor + A × (D / 10M)^(-alpha)
```

Minimize the **sum of squared residuals in nats** with equal weight for each budget. Use a fixed zero floor and a fitted nonnegative floor. For each exponent from 0.010 through 2.000 by 0.001, use least squares with a nonnegative amplitude and the specified floor constraint. Keep the smallest exponent in an exact tie. Report boundary solutions and the spread of the estimates. Resample whole boards with replacement 4,096 times, keeping the entire learning curve of a board together.

## Forecasting games

Use all 96 development openings against each opponent, both colors, draws worth half. Recheck the scores and game receipts. Hold the last result flat, or regress the log odds of the score on each of three predictors separately. Use log positions, policy KL with the zero-floor forecast and policy KL with the fitted-floor forecast. Add half a point to both earned and missed match points for the log odds calculation. Leave the flat baseline unsmoothed. Report bounds for any unfinished games. Do not drop them.

Resample all 50 four-ply opening families with replacement, keeping every start, color, opponent and budget in each selected family together. For the two KL rules, pair each of the 4,096 family draws with an independent board draw, refit the policy curve and refit the mapping to scores. Report central 95% intervals. Repeated samples of a family contribute their full game counts.

These intervals capture variation within the two development panels. They omit training-seed variance, changes to the data mix and error in the assumed functional form. Differences between rules give a separate indication of sensitivity. An inferred floor is specific to this training target and model. It cannot establish an Elo ceiling. No result here opens the [reserved comparisons](v64-local.md#decision) or authorizes a larger run.

## Reproduction

Follow the [local shell setup](v64-local.md#local-reproduction). Complete the original scaling report for each cutoff before running the [forecast](../../benchmarks/reporting/v64_refit.py). Run these commands with `10`, then `30`, then `60`. Each report verifies the prior frozen reports against their published hashes and refuses to overwrite a changed result.

```sh
cutoff=10
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_refit --work "$W" --through "$cutoff"
V64_REFIT_WORK="$W" V64_REFIT_CUTOFF="$cutoff" nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_refit
```

The SSD report is `work/v64/scale-eval/book-6411-refit-<cutoff>m.json`. Only the aggregate goes into `benchmarks/results/v64-refit-<cutoff>m.json`. The [record of predictions](../results/v64-refit.md) keeps every round separate.
