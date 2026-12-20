# Do the alternatives solve more puzzles that the teacher misses?

[Ordinary Book](../results/v64-recovery.md) solved 330 more complete
puzzle lines at 60M than at 10M. It lost 16 on balance on the 1,915 lines
that L1-long missed. Would a different use of training or inference
compute help on those lines? This exploratory analysis reuses existing
development evaluations. We chose it after the main scaling series, the
focus study and the 2M attention games, before training the three-pass
players and the matched Blunder series.

The main contrast is [three passes throughout](v64-depth.md) against
ordinary two-pass Book at 10M, restricted to lines L1-long missed. It
changes the number of times the student can update its representation
without adding fresh data, parameters or search. Show how many solutions
the players share and how often each succeeds alone. Give the paired
change and its 95% interval from 20,000 resamples using the
[original procedure](v64-recovery.md). Repeat with the other 8,085
lines and the subset missed by both L1-long and Pawn.

Include the following comparisons for context. Use seed 6411 throughout.

| Challenger | Reference |
| --- | --- |
| Late third pass, twelve heads, early single pass, focus, uniform | Two passes, six heads at 10M |
| Early single pass at 11.5M, ordinary at 12M | Two passes, six heads at 10M |
| Three visits to 10M positions | One visit to 30M positions |
| Book at 10M, 30M and 60M | Blunder at each matched budget |

Keep the original puzzle ordering, alternate final mate rule, player
weights and CPU evaluator fixed. Read the saved results by checksum
from the SSD. Verify that every common control gives the same per-line
answers, even if two studies stored them differently. Use the L1-long
and Pawn outcomes from the original analysis. Compute no new labels.

The intervals condition on the fitted players and describe differences
on these public cases. The comparisons share puzzles and training data.
The intervals for the secondary contrasts are descriptive, with no
correction for selection. A change in puzzles alone cannot establish
better play or explain why a feature worked. The
[game criteria](v64-local.md#decision) stay in force.

## Reproduce

Use the [local environment](v64-local.md#local-reproduction) after saving
the recovery, focus, attention, budget, depth, growth, replay and size
reports. The [comparison](../../benchmarks/reporting/v64_errors.py)
uses the published checksums to read the corresponding SSD records.

```sh
"$P" -B -m benchmarks.reporting.v64_errors --work "$W"
V64_ERRORS_WORK="$W" "$P" -B -m unittest tests.reporting.test_v64_errors
```
