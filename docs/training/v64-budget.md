# More heads or more fresh positions?

The two 2M twelve-head fits gained 1.99 match points over parity on
320 separate development starts. Their update times were 28–30% longer.
Before seeing the [ordinary 10M game results](v64-attention.md), we added
a comparison against spending a similar amount of time on additional data.

## Decision fixed before the 12M fit

Compare twelve-head Book at 10M positions with **six-head Book at 12M**.
Use seed 6411, ordinary Muon and AdamW, BF16, two traversals of the same
four shared blocks, 80% L1-long and 20% archive policy, and archive value
in both arms. Play greedily with one legal network decision per turn.
The twelve-head student has 997,958 weights, the six-head student 982,214.
Also compare the 12M player with ordinary six-head Book at 10M.

The twelve-head fit began at about 2,090 positions per second. The
original 10M six-head fit averaged 2,715 per second. The saved labeling
times for 10M and 12M are 1,877 and 2,383 seconds. These rates suggest
standalone times of about 6,660 and 6,800 seconds. Charge all updates
and one copy of every label in each standalone time. Call the comparison
approximately cost matched only if their measured totals are within 5%
of each other, using the larger over the smaller. Count the incremental
work separately. The timings apply to this Mac and these recorded runs.

Reuse the six-head control's 7.5M plateau with both optimizer states,
master parameters and random stream. Check both learning rates through
step 14,655. Continue on blocks 16–24, using seed and block number to
shuffle as in the longer ordinary schedules. Run at the plateau rate to
9M and then decay for 3M, ending at update 23,448. Verify the complete
trajectory against the source order and the saved 30M labels. This costs
4.5M additional training visits and no new label generation.

## Scorecard

The primary score is twelve heads at 10M versus six at 12M. Also play
six heads at 12M versus six at 10M, L1-long and Pawn. Reuse the matched
10M rival games. These are the 320 additional development families from
the [attention study](v64-attention.md), both colors, up to 320 plies
after the opening, draws worth half. Compare paired rival scores. Report
uncertainty over four-ply families and over individual cases for policy
KL, 10,000 full puzzle lines and both ending panels of 256. Report all
results even when the costs diverge. This is an opportunity-cost check
at one seed. The [promotion requirements](v64-local.md#decision) still
apply separately.

## Reproduce

Use the [local shell](v64-local.md#local-reproduction) after the ordinary
10M and 30M schedules. The [trainer](../../benchmarks/training/v64_budget.py)
reuses the original fit routine, checking the prefix rates, training order,
labels and saved state. The [report](../../benchmarks/reporting/v64_budget.py)
requires the longer attention result. It replays the four earlier rival
matches and adds four new matchups. Set a file named `STOP` under
`$W/v64/budget/6411/fresh` to interrupt. Clear the file before resuming.

```sh
V64_BUDGET_INPUTS="$W" "$P" -B -m unittest tests.reporting.test_v64_budget
caffeinate -i nice -n 9 "$P" -Bu -m benchmarks.training.v64_budget --work "$W" --execute
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_budget --work "$W"
V64_BUDGET_INPUTS="$W" V64_BUDGET_WORK="$W" nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_budget
```
