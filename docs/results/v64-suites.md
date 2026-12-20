# Where did Book gain match points?

**60M Book scored 52.54% against 30M on named theory, 54.10% on balanced theory and 54.30% on chaotic starts.** Against 10M the lead was clearer in all three groups. The difference between 30M and 60M against L1-long remains uncertain within each suite.

## The original development games

We separated the [existing games](v64-laws.md) after seeing the pooled 30M result. The [opening labels](../training/rev2-hybrid.md) predate these players. Book has 982,214 weights and chooses greedily in one network call, with two passes through four shared blocks. All players use seed 6411. We replayed every history and matched the original weights, starts, legal results and game counts. These are descriptive comparisons.

Chaotic starts accounted for 6.5 of the seven extra points against L1-long in these 192 games. The two models scored equally against L1-long on the balanced subset. They differed by half a point across 96 realistic games. The pooled result of 56.51% in direct play is sensitive to the opening mix.

| Opening type | Starts / families | 30M vs 10M, W / D / L | Direct score and 95% interval | 10M → 30M vs L1-long | 10M → 30M vs Pawn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Realistic | 48 / 17 | 27 / 44 / 25 | 51.04% (44.05–61.11) | 35.94% → 36.46% | 51.04% → 55.73% |
| Balanced | 16 / 5 | 10 / 19 / 3 | 60.94% (54.55–69.64) | 32.81% → 32.81% | 39.06% → 40.62% |
| Chaotic | 32 / 32 | 26 / 28 / 10 | 62.50% (55.47–69.53) | 27.34% → 37.50% | 46.88% → 58.59% |

The [paired score changes](../../benchmarks/results/v64-suites-30m.json) against L1-long were +0.52 percentage points on realistic openings (−8.78 to +6.94), zero on balanced openings (−13.33 to +19.23) and +10.16 on chaotic openings (+1.56 to +18.75). These intervals resample entire four-ply families 20,000 times, preserving each starting line and both colors. Four families occur in both the realistic and balanced subsets. Five families are too few for a stable balanced estimate. The intervals describe each subset separately and do not test for a difference between subsets.

## Check on more starts

After this breakdown and before playing any of the following games, we chose the existing [320-start development book](../../benchmarks/data/rev2_extra.py) for a separate check. This book was used in earlier work. It contains policy-sampled 14-ply histories from 320 different four-ply families. Two offline Stockfish searches, at 16,384 and 131,072 nodes, had to score the starting position within 100 centipawns of equal. Excluding previous opening families favors unusual lines. Treat these as roughly balanced policy openings. They cannot establish performance in mainstream opening theory.

Use the same 10M, 30M and 60M players, both colors, half a point for a draw and bounds for unfinished games after 320 plies. The primary readout is the paired change in score against L1-long. Also report Pawn and direct matches against all earlier main budgets. Keep these scores separate from the original 96 starts and from the fitted scaling curves. Verify the [training exclusions](../../benchmarks/results/v63-scale-holdout.json), the opening book receipt and disjoint four-ply families. Leave all reserved comparisons sealed.

### Ten to thirty million positions

**The gain against L1-long carried over to the larger set.** Across [3,200 completed games](../../benchmarks/results/v64-extra-30m.json), the 30M player gained 38 points in 640 games against L1-long and 42.5 against Pawn. The intervals below resample the 320 families with both colors together.

| Opponent | 10M, W / D / L | 30M, W / D / L | 10M → 30M score | Paired change in points, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| L1-long | 42 / 311 / 287 | 78 / 315 / 247 | 30.86% → 36.80% | +5.94 [+2.66, +9.22] |
| Pawn | 140 / 325 / 175 | 189 / 312 / 139 | 47.27% → 53.91% | +6.64 [+3.05, +10.23] |

Head to head, 30M won 177 games, drew 345 and lost 118. It scored **54.61% [52.03, 57.19]**. Both sets favor more data on this training trajectory. The second test falls short of 55% on its point estimate and changes the training budget. It cannot qualify an architecture or trainer for promotion. The two sets share no four-ply opening families but both use the same weights.

## Larger tests of theory, balance and chaos

We then [specified three further comparisons](../training/v64-openings.md) using the old published suites. Each contains 128 starts, played from both sides. All [3,840 games](../../benchmarks/results/v64-openings-30m.json) finished. The 10M and 30M weights are identical to those in the earlier tests. The named groups have 63 and 48 four-ply families. Of these, 18 and 12 also occur in the first test. The starting positions differ.

| Opening set | 30M vs 10M, W / D / L | Direct score with 95% interval | 10M → 30M vs L1-long | 10M → 30M vs Pawn |
| --- | ---: | ---: | ---: | ---: |
| Named theory | 64 / 143 / 49 | 52.93% [48.78, 56.65] | 33.01% → 38.09% | 47.46% → 55.27% |
| Balanced theory | 73 / 125 / 58 | 52.93% [48.75, 56.53] | 32.23% → 37.11% | 47.27% → 56.25% |
| Chaotic | 86 / 123 / 47 | 57.62% [53.52, 61.72] | 31.64% → 38.87% | 49.61% → 56.64% |

| Change in percentage points | vs L1-long, 95% interval | vs Pawn, 95% interval |
| --- | ---: | ---: |
| Named theory | +5.08 [−2.50, +12.10] | +7.81 [+2.34, +13.32] |
| Balanced theory | +4.88 [−0.34, +11.00] | +8.98 [+3.64, +13.84] |
| Chaotic | +7.23 [+1.56, +12.70] | +7.03 [+1.37, +12.89] |

The additional games temper the first impression that nearly all of the gain was specific to chaos. The estimate against L1-long on named theory rose by 13 match points out of 256 games. It remains too uncertain to conclude that more data consistently helps against L1-long in this setting. The direct score in balanced openings is also much closer to a tie than in the original 32 games. These are separate estimates on the same seed, without a formal test of differences across suites.

## The final doubling

On the [320 additional opening families](../../benchmarks/results/v64-extra-60m.json), **60M Book scored 52.97% against 30M**. It won 170 games, drew 338 and lost 132. The paired interval of 50.39–55.47% narrowly excludes parity. The estimate falls below 55%, even with twice the data. All 5,120 games in this report finished, including 2,560 games involving 60M.

| Opponent | 60M wins / draws / losses | Score and 95% interval | Change from 30M |
| --- | ---: | ---: | ---: |
| L1-long | 84 / 331 / 225 | 38.98% [36.41, 41.56] | +2.19 pp [−1.17, +5.47] |
| Pawn | 208 / 328 / 104 | 58.13% [55.39, 60.86] | +4.22 pp [+0.86, +7.58] |
| 10M Book | 185 / 351 / 104 | 56.33% [53.91, 58.75] | |
| 30M Book | 170 / 338 / 132 | 52.97% [50.39, 55.47] | |

Compared with 10M, the gain against L1-long was +8.13 points [+4.84, +11.41] and the gain against Pawn was +10.86 [+7.03, +14.61]. The smaller change from 30M against L1-long is less certain. The 10M and 30M comparisons share the same 60M games.

On the [original 96 starts](../../benchmarks/results/v64-suites-60m.json), 60M scored 49.48% against 30M. The realistic, balanced and chaotic groups gave 45.83%, 51.56% and 53.91%, respectively. All three intervals included parity. The realistic starts showed little change against L1-long (36.46% to 36.98%). These subsets are small, especially the five balanced families.

### Three sets of 128 openings

All [6,144 games through 60M](../../benchmarks/results/v64-openings-60m.json) finished. Each direct comparison uses 256 games per row. The 60M report includes scores for 10M and 30M against the fixed rivals and adds 3,072 new games. Keep the [earlier report](../../benchmarks/results/v64-openings-30m.json) for 30M against 10M.

| Starts | 60M vs 10M | 60M vs 30M, W / D / L | 60M vs 30M | 60M vs L1-long | 60M vs Pawn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Named theory | 56.84% [52.10, 61.46] | 59 / 151 / 46 | 52.54% [49.09, 56.62] | 41.80% | 60.74% |
| Balanced theory | 61.13% [57.36, 64.50] | 63 / 151 / 42 | 54.10% [50.75, 56.99] | 39.06% | 60.55% |
| Chaotic | 62.70% [58.79, 66.60] | 70 / 138 / 48 | 54.30% [50.00, 58.59] | 42.77% | 59.77% |

| Paired gain from 30M to 60M | vs L1-long, pp | vs Pawn, pp |
| --- | ---: | ---: |
| Named theory | +3.71 [−2.77, +10.98] | +5.47 [0.00, +10.37] |
| Balanced theory | +1.95 [−3.68, +6.90] | +4.30 [−1.02, +9.19] |
| Chaotic | +3.91 [−2.15, +10.16] | +3.13 [−2.54, +8.79] |

Only balanced theory had a direct lower bound strictly above 50% for this doubling. All three suites had positive estimates against both fixed opponents, with intervals reaching or crossing zero. The separate [switch experiment](v64-switch.md) checks what happens after move 30 from identical game histories.

## Reproduce

Use the [local shell setup](../training/v64-local.md#local-reproduction) after the corresponding main reports are available. The [breakdown](../../benchmarks/reporting/v64_suites.py) reuses completed games on the external drive.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_suites --work "$W" --through 30
V64_SUITE_WORK="$W" nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_suites
```

The [expanded comparison](../../benchmarks/reporting/v64_extra.py) plays the two fixed opponents and the direct match. All game records stay in `work/v64/extra-eval`. A file named `STOP` there interrupts only this comparison. Run again with 60 in place of 30 once the 60M fit and main comparison are complete. The extra games use a separate directory and the same referee as the main comparison.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_extra --work "$W" --through 30
V64_EXTRA_WORK="$W" V64_EXTRA_THROUGH=30 nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_suites
```
