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
