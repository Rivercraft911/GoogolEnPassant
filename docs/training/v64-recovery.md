# Where does extra training help?

Book learns an 80% L1-long and 20% archive policy. A lower imitation error can reflect copying more of L1-long's good moves, repeating more of its mistakes, or both. Check this on public cases with independent answers. Use no tournament reserve or training data for this evaluation.

## Counts to collect

This development analysis was specified after observing the 10M aggregate puzzle and ending scores. The 30M and 60M fits were still pending. Use the finished [982,214-weight Book schedules](v64-local.md) at 2M, 4M, 8M, 10M, 30M and 60M positions. All share seed 6411. Use one greedy policy call on each turn for Book, L1-long and Pawn.

1. Grade the same 10,000 full ChessBench lines. Accept alternative final checkmates as in the original grader. Split lines by the number of solver decisions, one, two, three or at least four. The opponent replies are supplied. A longer line can be harder for many reasons, so this split cannot measure how far a model plans ahead.
2. Grade the original 256 won and 256 drawn endgames with the same tablebase replies. Score successful conversion and successful defense separately. The players can reach different boards after the common start.
3. For each budget, count cases solved by both Book and L1-long, by Book alone, by L1-long alone and by neither. Repeat against Pawn. Count how many Book succeeds on when **both** references fail.
4. For adjacent budgets and each longer budget against 10M, count gains, losses and retained successes on fixed cases. Split these changes according to whether L1-long succeeded. Report net change over each subset with 95% paired case bootstrap intervals. Resampling the counts of improved, unchanged and regressed cases from a multinomial is equivalent to resampling individual paired differences.

The main comparison is 10M to 60M on full puzzles missed by L1-long. The other summaries are descriptive. The conditional intervals omit training seed and selection uncertainty. An empty subset has no estimate. An unchanged panel with zero disagreements gives a point interval and provides no estimate of rare future errors.

These results describe where the models succeed separately. A success on a failed teacher case does not establish how Book learned it. The reference answers, the archive and the teacher may overlap in ways we cannot observe. Use the separate [matched game criteria](v64-local.md#decision) to decide promotion.

## Follow-up after the first four budgets

The [initial counts](../results/v64-recovery.md) show little net improvement on the teacher's missed puzzles. The two groups may differ considerably in difficulty. As a secondary check, use only the lines exactly one fixed rival solves. Group by exact solver-turn count and 100-point puzzle rating band. Keep cells with examples in both groups and give each cell weight proportional to the smaller group count. Use the same cell weights for both groups. Report the fraction of cases covered and the change in Book's solve rate from 2M to 10M, then 10M to 30M and 60M. Compare those changes, resampling paired cases within each group and cell. The intervals condition on the selected cells. This comparison is descriptive and cannot rule out tactical theme, training overlap, initial skill or other differences.

## Follow-up with different training targets

The difficulty comparison leaves a ten-point gap between the two groups at 2M. Use three existing [matched pairs](../results/rev2-confirmation.md) of 10M Book models to compare training targets on identical cases. These are earlier fits on the original V63 training selection. They are separate from the V64 scaling series.

The main question is whether adding L1-long to archive supervision improves the solve rate on the 1,915 public lines L1-long misses. Compare 80% L1-long plus 20% archive against 100% archive with the same value target. Each pair must share its initialization, seed, batch order, schedule and backend. Use all three seeds, 6221–6223. Average the three differences on each puzzle and resample those paired differences 20,000 times. Report the three seed effects and a conditional interval. Include the 8,085 lines the teacher solves, the full panel and the 1,561 missed by both rivals as secondary comparisons. Compute the same summaries on the familiar 256 won and 256 drawn endings where there are enough observations to give a useful denominator.

This comparison tests the overall change in targets, which also changes the density of supervision. It cannot distinguish the value of complete move probabilities from teacher-specific information. Do not open any reserved materials or treat the historical models as additional V64 seeds.

## Follow-up with two dense teachers

The historical [Blunder teacher trial](../results/rev2-transfer.md) held the 80/20 mix fixed but changed the source of the dense policy. Its overall puzzle deficit for BT4 students is known. Use the saved public cases to test for a compensating gain on lines that L1-long missed. Compare BT4 minus L1-long student at 5M positions for the two existing paired seeds, 6341 and 6342. Use the same subsets and resampling as above. Verify that all full-panel comparisons reproduce the earlier report. Do not pool these Blunder trials with the 10M Book comparison.

## Run

After grading a main endpoint, run the [comparison](../../benchmarks/reporting/v64_recovery.py) with the [local environment](v64-local.md#local-reproduction). Choose 10, 30 or 60 for the largest completed budget. The program validates the trajectory and reuses the per-case receipts under `work/v64/scale-eval/panels`. The two fixed rivals have a separate cache. Each estimate uses 20,000 paired draws.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_recovery --work "$W" --through 10
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_puzzle_match --work "$W" --through 10
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_targets --work "$W"
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_dense --work "$W"
```

The targets command uses the existing six historical Book checkpoints. It checks the original confirmation report, the saved puzzle and ending checksums for the three blend models and the two rival receipts. The archive players' new case flags stay on the SSD. The dense comparison checks all four Blunder players against the transfer report and uses the same rival receipts. Report counts without interval estimates for subsets below 25 cases.
