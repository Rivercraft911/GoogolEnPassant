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
