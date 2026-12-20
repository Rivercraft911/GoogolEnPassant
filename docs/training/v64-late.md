# Does the late third pass still help at 60M?

At 10M, [adding a third pass during decay](../results/v64-depth.md)
improved the score against L1-long by 4.53 points on 320 additional
development openings. The late model converted 15 more won endings and
scored 50.78% against ordinary Book on those openings. It achieved
nearly the same change against L1-long as training at three passes from
scratch, with 26% of the extra update time. We chose this follow-up
after seeing those results. It tests whether that gain carries to the
largest local budget.

## Matched fit

Restore the [ordinary 60M trajectory](v64-local.md) at 45M, after update
87,930 and before the first decay step. Change from two to three passes
through the same four blocks for the final 15M training visits, then
use three passes during play. Verify weights, both optimizer states, the
random stream, 120 block identities, learning rates and permutations.
Use exactly the 60M control's original data, teacher targets, seed 6411,
982,214 parameters, batch schedule and 117,240 updates. Each player
selects the most likely legal move in a single network call. No search,
new labels, extra positions or cloud work. Allow about 130 minutes on
the M4 Pro for the new training. Retain the control unchanged.

## Questions set before training

1. On the 320 policy opening families, what is the change in score
   against **L1-long** for late versus ordinary 60M Book? Subtract
   the corresponding 10M gain within each opening to estimate how the
   benefit changed. Report both paired intervals. We chose the 10M
   comparison after seeing a positive result. It can overstate the
   expected gain.
2. Does the late model beat ordinary Book directly and improve against
   Pawn? Compare the same measurements across 10M and 60M. Check
   the [initial 96 starts](v64-evaluation.md) at 60M separately.
3. Does the late model solve more complete lines, including the
   [1,915 lines L1-long missed](../results/v64-recovery.md)? Report
   the V59 policy KL, all 10,000 public puzzle results, 256 won endings
   and 256 drawn endings against ordinary Book.
4. What is the extra cost of the third pass? Report the actual update
   time and block applications. Both 60M players use the same labels.
   Inference goes from eight to twelve block applications per move.

Count a draw as half a point, cap play at 320 plies after each opening,
and use both bounds for unfinished games. Resample four-ply families
20,000 times, retaining both colors, budgets and players. Use paired
cases on the fixed panels. Run every comparison, even if the primary
gain vanishes. Treat these as development results. A gain against
L1-long alone cannot clear the [promotion requirements](v64-local.md#decision).
Do not open the reserved games or start larger pretraining.

## Reproduce

Use the [local shell](v64-local.md#local-reproduction) after the 60M
control and expanded 10M depth evaluation. The first command loads the
45M state on CPU and compares both learning-rate schedules over the
29,310 remaining updates. The [trainer](../../benchmarks/training/v64_late.py)
uses the same third-pass routine as at 10M, with a new run directory
under `$W/v64/late/6411`. Use a `STOP` file there to interrupt it and
remove the file before restarting.

The [comparison](../../benchmarks/reporting/v64_late.py) reuses 3,200
10M games and 1,664 games between 60M Book and the two rivals. It adds
2,496 new games. Replay every saved game when checking the output.

```sh
"$P" -B -m benchmarks.training.v64_late --work "$W"
V64_LATE_INPUTS="$W" "$P" -B -m unittest tests.reporting.test_v64_late
caffeinate -i nice -n 9 "$P" -Bu -m benchmarks.training.v64_late --work "$W" --execute
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_late --work "$W"
V64_LATE_INPUTS="$W" V64_LATE_WORK="$W" nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_late
```
