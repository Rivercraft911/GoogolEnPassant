# Twelve heads or more fresh positions at the same cost?

**Twelve heads at 10M scored 51.48% against six heads at 12M**
(95% interval 48.91–54.06%). The twelve-head player gained 3.98 points
against L1-long, while its lead against Pawn was uncertain. It converted
six fewer won endings. The [55% match and endgame criteria](../training/v64-local.md#decision)
remain unmet. Keep six heads as the reference.

[Design](../training/v64-budget.md) · [Paired results](../../benchmarks/results/v64-budget.json) ·
[Same-data comparison](v64-attention.md)

## Time on the M4 Pro

| Heads | Positions | Weights | Label minutes | Training minutes | Total minutes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 10M | 982,214 | 31.3 | 61.4 | 92.7 |
| 12 | 10M | 997,958 | 31.3 | 79.5 | 110.8 |
| 6 | 12M | 982,214 | 39.7 | 73.7 | 113.4 |

The two longer totals differ by 2.36%, within the planned 5% margin.
These estimates count one copy of every label and all the updates
for a standalone fit. The added run actually used **27.3 minutes**
of training. It restored the complete six-head optimizer at 7.5M,
continued at the plateau rate to 9M, and decayed to 12M. The 4.5M
additional visits all used cached labels.

## Games at seed 6411

Each student trained on the same 80/20 L1-long and archive policy blend
with archive value. Each played with a single greedy call and two passes
through the four shared blocks.

| Player | vs L1-long | vs Pawn | Policy KL ↓ | Full lines / 10,000 | Won endings / 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Six heads, 10M | 30.86% | 47.27% | 0.17762 | 7,297 | 200 |
| Twelve heads, 10M | 35.16% | 52.42% | 0.16443 | 7,356 | 209 |
| Six heads, 12M | 31.17% | 50.70% | 0.17112 | 7,327 | 215 |

| First player vs second | W / D / L | Direct score | Difference vs L1-long, points | Difference vs Pawn, points |
| --- | ---: | ---: | ---: | ---: |
| Twelve at 10M vs six at 12M | 148 / 363 / 129 | 51.48% [48.91, 54.06] | +3.98 [+0.55, +7.50] | +1.72 [−2.11, +5.55] |
| Six at 12M vs six at 10M | 148 / 354 / 138 | 50.78% [48.36, 53.28] | +0.31 [−2.89, +3.59] | +3.44 [0.00, +6.88] |

All 2,560 new games and 2,560 reused rival games finished. Draws count
half. Intervals use 20,000 paired resamples over the same 320 opening
families. Each resample keeps both colors and every player together
for each paired contrast. Rounding follows calculation of differences.

## What does the extra spending buy?

Twelve heads reduced KL by 0.00669 nats per board [0.00433, 0.00906]
against the 12M control. On complete lines the lead was +0.29 percentage
points [−0.33, +0.91]. Win conversion changed by −2.34 points
[−7.03, +2.34]. All players defended all 256 drawn endings. These
intervals use paired cases. A material loss in conversion remains possible.

With the opponent fixed to L1-long, increasing head count looks more
promising than increasing the budget from 10M to 12M. The same-data
and similar-cost tests share a seed and both 10M players' rival games.
In the [opening study](v64-head-openings.md), the 10M twelve-head
player scored 50.39% against the 12M control on named lines, 53.71%
on balanced theory and 47.85% on chaotic starts.
