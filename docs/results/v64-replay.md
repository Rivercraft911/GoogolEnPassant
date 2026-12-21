# Thirty million training visits with fresh or repeated positions

**The two Books were nearly even in games.** Repeating 10M
positions three times earned 49.84% against Book trained on
30M fresh positions. It solved 19 more puzzles, converted four fewer
won endings and would save 26.48% of preparation and training at
a common update speed. The ending sample leaves too much uncertainty
to adopt the cheaper schedule.

[Plan and thresholds](../training/v64-replay.md) ·
[Paired results](../../benchmarks/results/v64-replay.json) ·
[Earlier two-visit Blunder comparison](rev2-scaling.md)

## What changed

Both 982,214-weight Book models shared the first 10M visits of the
ordinary 30M fit up to step 19,540. We restored that exact state,
including the optimizer, before learning rates declined. One branch
saw another 20M fresh boards. The other saw the same 10M twice more,
with a new row permutation each time. We checked every block and
permutation against the plan. Both finished 58,620 updates with
seed 6411, the 80/20 policy target and the archive value. Both
used two reasoning passes in one greedy call per move.

## Match points

| Training data | vs fresh Book | vs L1-long | vs Pawn |
| --- | ---: | ---: | ---: |
| 320 starts, fresh | — | 36.80% | 53.91% |
| 320 starts, repeated | 49.84% [47.34, 52.42] | 39.06% | 54.61% |
| 96 starts, fresh | — | 36.20% | 54.17% |
| 96 starts, repeated | 48.70% [44.06, 53.21] | 39.84% | 55.99% |

On the primary set, the repeated player won 140 games, drew 358
and lost 142. That is 319 of 640 points, one below a tie. It won
43, drew 101 and lost 48 on the original 96 starts.

Against L1-long on the primary set, its score rose 2.27 percentage
points [−0.94, +5.39] relative to fresh training. Against Pawn the
change was +0.70 [−2.89, +4.30]. On the original starts the changes
were +3.65 [−1.62, +8.84] and +1.82 [−4.87, +8.47]. All four
intervals include zero. All 4,160 games finished.

Every matchup used both colors. Draws earned half a point. There
were 2,496 new games plus 1,664 rechecked games for the fresh player.
The larger set has 320 opening families. The original set has 50
families. The 95% intervals use paired families for games and paired
cases for puzzles, endings and policy error. Both sets share the
trained players.

## Puzzles and endings

| Data | Policy KL ↓ | Full lines / 10,000 | Won endings / 256 | Draws held / 256 |
| --- | ---: | ---: | ---: | ---: |
| Fresh | 0.14545 | 7,523 | 230 | 256 |
| Repeated | 0.14605 | 7,542 | 226 | 256 |

Repeating positions increased KL by 0.00060 nats [−0.00055, +0.00176]
on 8,192 development boards. Complete puzzle success changed by +0.19
percentage points [−0.27, +0.66]. The difference in win conversion
was −1.56 points [−5.47, +2.34]. Both models held all 256 draws.

For a cheaper schedule to merit confirmation we wanted its lower
95% bound above 47% against the fresh model. We also required lower
bounds above −1 percentage point on puzzles and −2 points on both
ending measures. The match, puzzles and draw defense passed. The data
cannot rule out more than two points of lost win conversion. Keep
fresh data as the default when available. We use 55% as the separate
[threshold for switching to a stronger recipe](v64.md#when-to-change-the-training-recipe).

## Cost on the M4 Pro

| Training data | Unique compressed inputs | Preparation | Measured updates | Measured total | Total at common speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh | 5.65 GB | 108.7 min | 229.9 min | 338.6 min | 286.6 min |
| Repeated | 1.89 GB | 32.8 min | 188.8 min | 221.7 min | 210.7 min |

Reusing labels saved 75.9 minutes of preparation at these measured
rates. Each student read 60 blocks in all. The Mac ran parts of the
original fit at reduced power. The measured difference therefore
includes a large change in training speed. Using the same 2,810
positions/s for both, measured on the final 7.5M visits of fresh
Book, puts the preparation and update savings at **26.48%**.

Totals charge each run for preparing its inputs and learning from
the first 10M. This experiment actually reused all the labels and
that checkpoint, so it needed 119.6 minutes of new optimizer work.
These times exclude verification, evaluation and file transfer.
One seed and these budgets cannot establish what three visits
to a much larger dataset would buy.
