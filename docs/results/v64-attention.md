# Twelve heads improved the fit more than the game score

**Keep six heads for the main series.** At 2M positions on a second seed,
twelve heads scored **51.80%** against six. At 10M on the original seed
the score was **52.58%**. Neither reached the [55% criterion](../training/v64-local.md#decision)
or excluded parity. The extra heads improved policy prediction on all
three fits and took roughly 30% more time for student training.
At 10M both rival scores improved. In a [similar time budget](v64-budget.md)
twelve heads scored 51.48% against six trained on 12M positions.

[Study design](../training/v64-attention.md) · [Scores and paired intervals](../../benchmarks/results/v64-attention.json) ·
[First result](v64-heads.md)

## The same 320 additional opening families for every pair

| Budget | Seed | Twelve vs six, W / D / L | Score and 95% interval | Change vs L1-long, points | Change vs Pawn, points |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2M | 6411 | 167 / 334 / 139 | 52.19% [49.61, 54.84] | +1.41 [−1.56, +4.38] | +0.78 [−2.89, +4.45] |
| 2M replication | 6412 | 175 / 313 / 152 | 51.80% [49.14, 54.37] | +2.42 [−0.86, +5.62] | +4.06 [+0.23, +7.89] |
| 10M | 6411 | 157 / 359 / 124 | 52.58% [49.92, 55.31] | +4.30 [+0.78, +7.81] | +5.16 [+1.41, +8.91] |

The initial 55.47% came from 96 starts in 50 families used in model
selection. The first row above uses the same weights on separate
development families. The second row was the primary replication.
Pooling the two 2M seeds, twelve heads scored **51.99% [50.16, 53.79]**.
The paired gain against L1-long was +1.91 points [−0.35, +4.14], and
against Pawn it was +2.42 [−0.23, +5.12].

Each pairing used both colors and counted draws as half. All 9,600
games finished, including 1,280 reused 10M rival games. The 20,000
bootstrap samples keep both colors together, and both seeds for the
pooled result. The intervals describe variation across these opening
families with fixed players. They do not cover fresh training seeds.

## What changed on the board

| Positions | Seed | Heads | Policy KL ↓ | Puzzles / 10,000 | Won endings / 256 | vs L1-long | vs Pawn | Updates in minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2M | 6411 | 6 | 0.27341 | 6,479 | 172 | 19.92% | 34.30% | 10.9 |
| 2M | 6411 | 12 | 0.25327 | 6,542 | 169 | 21.33% | 35.08% | 14.2 |
| 2M | 6412 | 6 | 0.26696 | 6,506 | 172 | 20.55% | 34.14% | 11.1 |
| 2M | 6412 | 12 | 0.25420 | 6,615 | 183 | 22.97% | 38.20% | 14.2 |
| 10M | 6411 | 6 | 0.17762 | 7,297 | 200 | 30.86% | 47.27% | 61.4 |
| 10M | 6411 | 12 | 0.16443 | 7,356 | 209 | 35.16% | 52.42% | 79.5 |

All six players defended all 256 drawn endings. At 10M, twelve heads
reduced KL against the blended target by 7.42% across 8,192 boards.
They solved 59 more complete lines (+0.59 [−0.01, +1.20] points) and converted
nine more wins (+3.52 [−1.95, +8.98] points).

The 10M lower bound on win conversion narrowly cleared the −2 point
threshold. All three 10M panel comparisons cleared their margins.

Each pair used the same shuffled positions, 80/20 policy blend,
archive value and two passes through four shared blocks. The six-head
network has 982,214 weights and the twelve-head network has 997,958.
All played greedily with one network call per move. The 2M pairs used
the batched optimizer and Metal gradient. The 10M pair used the ordinary
trainer. The difference between budgets therefore mixes two changes.

## Cost

At 10M, adding 1,877.5 seconds of teacher work to each standalone run
brings the totals to 92.7 and 110.8 minutes. Twelve heads cost 19.51%
more overall. The actual challenger reused the labels. The
[12M comparison](v64-budget.md) checks what the standard
model can do with a similar amount of time spent on fresh positions.
