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

## Run

After grading a main endpoint, run the [comparison](../../benchmarks/reporting/v64_recovery.py) with the [local environment](v64-local.md#local-reproduction). Choose 10, 30 or 60 for the largest completed budget. The program validates the trajectory and reuses the per-case receipts under `work/v64/scale-eval/panels`. The two fixed rivals have a separate cache. Each estimate uses 20,000 paired draws.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_recovery --work "$W" --through 10
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_puzzle_match --work "$W" --through 10
```
