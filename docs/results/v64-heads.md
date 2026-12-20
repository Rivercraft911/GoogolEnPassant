# Twelve attention heads improved the first 2M comparison

**Twelve heads scored 55.47% against six** over 192 games (95% interval
51.02–59.69%). The student reduced policy KL and finished 63 more
puzzles. It needed 30% more training time. This was a conditional follow-up
on one seed, and the scores against the other opponents moved in opposite
directions. Keep the six-head control for the main series.

[Study design](../training/v64-heads.md) · [First comparison](../../benchmarks/results/v64-heads.json) ·
[Including twelve heads](../../benchmarks/results/v64-heads-extended.json) ·
[Earlier shapes](v64-geometry.md)

## Changing the number of heads

Each student used the same 2M positions, 3,908 updates, 80/20 policy blend
and archive value at seed 6411. All used the accelerated recipe, including
batched Muon and the Metal bias gradient. All made one greedy network call
per move, with two passes through four shared blocks. The head count also
changes the number of learned biases and some projections.

| Width × heads | Parameters | Policy KL ↓ | Full lines / 10,000 | Won endings / 256 | vs L1-long | vs Pawn | Student positions/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 144 × 6 | 982,214 | 0.27341 | 6,479 | 172 | 19.27% | 36.46% | 3,050 |
| 144 × 9 | 990,070 | 0.26497 | 6,430 | 170 | 20.31% | 38.28% | 2,670 |
| 144 × 12 | 997,958 | 0.25327 | 6,542 | 169 | 24.48% | 32.29% | 2,347 |
| 128 × 4 | 965,430 | 0.29775 | 6,241 | 176 | 20.31% | 30.99% | 3,669 |
| 128 × 8 | 975,862 | 0.27292 | 6,436 | 189 | 16.15% | 33.85% | 2,970 |

All players defended all 256 drawn endings. The first comparison tested
nine heads at width 144. Its 3.09% reduction in KL on the 8,192 V59 boards
passed the 1% threshold to try twelve heads. The twelve-head reduction was
7.37%, or 0.02014 nats per board [0.01697, 0.02333]. At width 128, doubling
the head count recovered 195 puzzle solutions at the cost of most of the
speed advantage over six-head Book.

## Direct games

| Challenger vs control | W / D / L | Score and 95% interval | Puzzle change in points | Conversion change in points |
| --- | ---: | ---: | ---: | ---: |
| 144 × 9 vs 144 × 6 | 40 / 103 / 49 | 47.66% [42.73, 51.69] | −0.49 [−1.16, +0.19] | −0.78 [−7.81, +6.25] |
| 144 × 12 vs 144 × 6 | 60 / 93 / 39 | 55.47% [51.02, 59.69] | +0.63 [−0.07, +1.32] | −1.17 [−7.81, +5.47] |
| 128 × 8 vs 128 × 4 | 56 / 95 / 41 | 53.91% [49.38, 59.09] | +1.95 [+1.23, +2.68] | +5.08 [−1.56, +12.11] |
| 128 × 8 vs 144 × 6 | 49 / 95 / 48 | 50.26% [44.55, 55.00] | −0.43 [−1.11, +0.25] | +6.64 [0.00, +13.28] |

Both colors of each of 96 development starts appear in each matchup. Draws
count half. The intervals resample 50 four-ply families for games and paired
cases for puzzles, endings and KL. They describe these fitted players and
do not account for selecting among configurations. All 2,880 games in the
extended report finished, including 960 reused games from the original study.

Against L1-long, twelve heads gained 5.21 points [−0.44, +10.57] relative
to six. Against Pawn the change was −4.17 [−10.06, +2.78]. Neither result
establishes transfer. The conversion interval still permits a material loss.
The accelerated six-head model had scored [45.31% against ordinary
Book](v64-geometry.md#does-the-accelerated-recipe-preserve-strength).

## What it costs

The 144-channel models spent 655.7, 749.1 and 852.3 seconds on updates at
six, nine and twelve heads. Adding 347.7 seconds once per standalone fit for
labeling raises the cost of twelve heads by 19.59% against six. The actual
runs reused all four cached blocks. The measurements are sequential on the
same M4 Pro. They do not establish that twelve heads beat six at equal time.

The direct score clears the numerical match threshold for this screen.
The [remaining criteria](../training/v64-local.md#decision) require a new
training seed, different openings, checks for regressions and transfer to
both opponents. A [longer comparison](../training/v64-attention.md) using the ordinary trainer also matters
because the current reference lost its direct match with ordinary Book.
