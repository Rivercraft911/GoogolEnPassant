# Estimating an intermediate Book without another cooldown

[Model Merging in Pre-training of Large Language Models](https://arxiv.org/abs/2505.12082) and [Warmup-Stable and Merge](https://arxiv.org/abs/2507.17634) study whether combining weights from the stable learning-rate phase can approximate a separate decay phase. Book uses a small recurrent chess transformer with a mixture of Muon and AdamW. The language results motivate this experiment. They give no estimate for our models.

## Decision before gathering weights

Keep the [main study](v64-local.md) unchanged. Save exact copies of selected training checkpoints in a separate SSD directory as the existing trainer reports complete blocks. Do not change the optimizer, warmup, learning rate, gradient, batch order or main state files.

| Positions at evaluation | Source of the continuing sequence | First point | Last point | Increments | Extra visits for a separate decay |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10M | 30M fit | 7.5M | 10M | 5 | 2.5M |
| 30M | 60M fit | 22.5M | 30M | 15 | 7.5M |

The first point in each row is the exact pre-decay state of the shorter, completed player. Validate all later points against the longer fit's record. The three players in each comparison see the same boards in the same order, at seed 6411. Evaluate the original shorter player, the unmodified later checkpoint at the same budget and a single set of averaged weights. All have 982,214 parameters, two traversals and one greedy call per decision. No ensembles or reserved cases.

For each block of 977 updates, take the mean of the original shorter schedule's learning rates divided by the corresponding constant learning rate. Check both optimizer groups. Call the resulting fraction for block i `a[i]`. Starting at the shared point, add each continuing model's block displacement multiplied by `a[i]`. This equals a convex combination of consecutive weights when the rates are nonincreasing. Use FP64 for accumulation and publish FP32. Average only model weights. Never reuse an averaged optimizer. The gradients and optimizer states after the first step depend on the changed path, so matching update coefficients can give a different model.

## Evaluation and cost

For 10M and 30M compare all three players' policy KL on 8,192 V59 boards. Report the paired differences and the fraction of the raw checkpoint's gap to the finished model that averaging closes. Leave that fraction undefined if the raw checkpoint already matches or beats the finished one.

For the averaged models also run the [development evaluation](v64-evaluation.md), including direct games against each finished peer, fixed opponents and paired differences on puzzles and endings. Report the uncertainty conditional on the single shared training seed.

* Treat a merge as a possible low-cost estimate of policy loss only if the upper 95% bound on its added KL is at most 0.002 nats at **both** budgets. At 10M this is about 1% of the loss and a fifth of the 8M to 10M change. Also require that its KL beats the ordinary unmerged checkpoint at each budget.
* Do not use game results from merged weights as estimates for the finished players unless both direct paired lower bounds are at least 45%, no fixed-opponent lower bound shows a drop beyond five percentage points, and all tactical and ending checks meet the original margins. Never replace the actual main results or relax the [promotion criteria](v64-local.md#decision).
* Preserve additional windows for a possible 20M and 40M comparison while the source training runs. These optional points require separate completed controls for a claim about fidelity. They stay out of the frozen forecasts.

If successful at 10M and 30M, this technique would let a future 60M trajectory supply estimates at both budgets using 60M training visits in place of 70M. This would avoid 10M training visits, or 14.3%, for those three measurements. It saves no teacher work, no time on a single final player and no optimizer visits on this validation experiment. Keep the cost of saving, combining and evaluating the extra weights separate.

## Retain the windows

With the [local shell setup](v64-local.md#local-reproduction), send the training command's standard output through the [log reader](../../benchmarks/training/v64_series_log.py). It exits when that command exits. The training process writes its completed state and cursor before printing a block. The reader copies that state to `work/v64/merge`, checks the digest and retains each optional branch point under `work/v64/forks`. For the second comparison change the donor to 60.

```sh
set -o pipefail
donor=30
caffeinate -i nice -n 9 "$P" -Bu -m benchmarks.training.v64_scale fit \
  --work "$W" --budget "$donor" --seed 6411 --execute | \
  nice -n 17 "$P" -Bu -m benchmarks.training.v64_series_log --work "$W" --donor "$donor"
```

A failed copy causes a diagnostic error after the log closes. Check the main completion receipt separately. An incomplete window cannot be scored. The shorter player's starting point remains available in its own `prefix.safetensors`.

## Rebuild and compare

Once the longer fit has completed, run the [CPU comparison](../../benchmarks/reporting/v64_merge.py) with the shorter budget. The [weight builder](../../benchmarks/training/v64_merge.py) checks the entire optimizer state against each published trajectory entry, reloads the two inference models and checks every saved tensor. The evaluator requires the original player's scores, panels and losses to reproduce before recording the result.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_merge --work "$W" --budget 10
```

Use `--budget 30` after the 60M fit. The reports are in `work/v64/scale-eval`. Each includes the checkpoint coefficients and the time used to copy states and to reconstruct both models. That time excludes scoring and the shared validation of the main runs.
