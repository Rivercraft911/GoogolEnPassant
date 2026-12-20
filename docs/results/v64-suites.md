# Where did Book gain match points?

**Chaotic starts accounted for 6.5 of the seven extra points against L1-long** when Book went from 10M to 30M. The two models scored equally against L1-long on the balanced subset. They differed by half a point across 96 realistic games. The pooled result of 56.51% in direct play is sensitive to the opening mix.

## The original development games

We separated the [existing games](v64-laws.md) after seeing the pooled 30M result. The [opening labels](../training/rev2-hybrid.md) predate these players. Book has 982,214 weights and chooses greedily in one network call, with two passes through four shared blocks. All players use seed 6411. We replayed every history and matched the original weights, starts, legal results and game counts. These are descriptive comparisons.

| Opening type | Starts / families | 30M vs 10M, W / D / L | Direct score and 95% interval | 10M → 30M vs L1-long | 10M → 30M vs Pawn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Realistic | 48 / 17 | 27 / 44 / 25 | 51.04% (44.05–61.11) | 35.94% → 36.46% | 51.04% → 55.73% |
| Balanced | 16 / 5 | 10 / 19 / 3 | 60.94% (54.55–69.64) | 32.81% → 32.81% | 39.06% → 40.62% |
| Chaotic | 32 / 32 | 26 / 28 / 10 | 62.50% (55.47–69.53) | 27.34% → 37.50% | 46.88% → 58.59% |

The [paired score changes](../../benchmarks/results/v64-suites-30m.json) against L1-long were +0.52 percentage points on realistic openings (−8.78 to +6.94), zero on balanced openings (−13.33 to +19.23) and +10.16 on chaotic openings (+1.56 to +18.75). These intervals resample entire four-ply families 20,000 times, preserving each starting line and both colors. Four families occur in both the realistic and balanced subsets. Five families are too few for a stable balanced estimate. The intervals describe each subset separately and do not test for a difference between subsets.

## Check on more starts

After this breakdown and before playing any of the following games, we chose the existing [320-start development book](../../benchmarks/data/rev2_extra.py) for a separate check. This book was used in earlier work. It contains policy-sampled 14-ply histories from 320 different four-ply families. Two offline Stockfish searches, at 16,384 and 131,072 nodes, had to score the starting position within 100 centipawns of equal. Excluding previous opening families favors unusual lines. Treat these as roughly balanced policy openings. They cannot establish performance in mainstream opening theory.

Use the same 10M, 30M and 60M players, both colors, half a point for a draw and bounds for unfinished games after 320 plies. The primary readout is the paired change in score against L1-long. Also report Pawn and direct matches against all earlier main budgets. Keep these scores separate from the original 96 starts and from the fitted scaling curves. Verify the [training exclusions](../../benchmarks/results/v63-scale-holdout.json), the opening book receipt and disjoint four-ply families. Leave all reserved comparisons sealed.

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
