# Does the twelve-head result repeat?

At 2M positions the [conditional twelve-head model](../results/v64-heads.md)
scored 55.47% against the accelerated six-head reference. We chose this
follow-up after seeing those results. It tests two risks. A favorable seed
or opening set could explain the win. The gain might also disappear with
the ordinary trainer or more data.

## Fixed trials

| Comparison | Seed | Positions | Optimizer and gradient | Six heads | Twelve heads |
| --- | ---: | ---: | --- | --- | --- |
| Original, on additional openings | 6411 | 2M | Batched Muon, Metal bias gradient | Reuse | Reuse |
| Replication | 6412 | 2M | Batched Muon, Metal bias gradient | Train | Train |
| Longer fit | 6411 | 10M | Original Muon and gradient | Reuse | Train |

Keep width 144, feed-forward width 304, four shared blocks, two passes,
BF16, batch size 512, 256 warmup steps and a final quarter of decay.
Six heads have 982,214 parameters and twelve have 997,958. The two arms
at each budget use the same 80/20 teacher and archive policy, value target,
board order and seed. Different parameter shapes can change initialization.
Both 2M fits use four verified blocks and 3,908 updates. Both 10M fits use
twenty blocks and 19,540 updates. The longer challenger starts from scratch.
Complete all comparisons regardless of the first result. No new labels.

## Evidence

The **primary replication** is the direct score of twelve versus six heads
at 2M with seed 6412 on the [320 additional development families](../results/v64-suites.md).
These four-ply families are disjoint from the 50 used to select twelve
heads. They have been used to evaluate the scaling series. They remain
development evidence. Run every row on the same 320 starts, keeping
both colors. A matchup has 640 games, draws count half and the cap is
320 plies after each opening. Every player makes a single greedy network
call. Also play each student against L1-long and Pawn. Pair direct games
and the score changes against each rival by family. Use 20,000 bootstrap
samples, keeping related colors and seeds together for a pooled 2M result.
Report the two seeds separately even when pooling them.

The 10M comparison tests strength with the training recipe used for
scaling. It changes both the budget and the trainer relative to the
accelerated comparison. It cannot isolate either change. Measure policy
KL on V59, complete lines on 10,000 public puzzles, 256 won endings and
256 drawn endings in each comparison. Use the same paired cases and
report measured training and label costs for each player.

Apply the [existing criteria](v64-local.md#decision) without changing
thresholds. Seek at least 55% in the replication, with a paired 95% lower
bound above 50%. The longer fit must also justify its cost and clear the
same match threshold to recommend scaling this shape. Check the lower
bounds on puzzles and both ending measures and positive transfer to both
rivals. All evidence here is exploratory. Keep the protected evaluation
sealed and continue the main scaling fit with six heads.

## Reproduction

Use the [SSD environment](v64-local.md#local-reproduction), the finished
10M control, the 60M evaluation receipts and both earlier attention reports.
The [trainer](../../benchmarks/training/v64_attention.py) saves the full
state every 500,000 positions. Use a file named `STOP` in
`$W/v64/attention` to interrupt at a check. Remove it before restarting
the same command. The [evaluator](../../benchmarks/reporting/v64_attention.py)
replays the previous games before adding the next pair. It reuses the two
existing ordinary 10M rival matches. Of the 9,600 games, 8,320 are new.

```sh
"$P" -B -m unittest tests.training.test_v64_attention tests.reporting.test_v64_attention
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_attention --work "$W" --through original
caffeinate -i nice -n 9 "$P" -Bu -m benchmarks.training.v64_attention --work "$W" --arms six twelve --execute
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_attention --work "$W" --through replication
caffeinate -i nice -n 9 "$P" -Bu -m benchmarks.training.v64_attention --work "$W" --arms long --execute
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_attention --work "$W" --through longer
V64_ATTENTION_WORK="$W" nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_attention
```
