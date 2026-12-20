# How much of Book's learning curve can we predict?

**Policy error fell by 32.3% over the first two doublings.** The 2M, 4M and 8M players were fully trained, each with its own decay. We reused their early training with the 10M Book, spending 3.5M additional visits and no extra teacher labels. All four share one training seed, 6411. The 982,214-parameter network scores legal moves in one forward call.

[Training design](../training/v64-local.md) · [Early fit protocol](../training/v64-forks.md) · [Frozen loss estimates](../../benchmarks/results/v64-early.json)

## Early observations

| Fresh positions | Policy KL in nats | Reduction vs previous budget | Same first choice as target | Same first choice as L1-long |
| --- | ---: | ---: | ---: | ---: |
| 2M | 0.27608 |  | 62.02% | 67.54% |
| 4M | 0.22459 | 18.65% | 65.56% | 71.58% |
| 8M | 0.18689 | 16.79% | 68.10% | 74.96% |

All measurements use the 8,192 familiar V59 development boards. The target contains 80% L1-long policy and 20% archive policy. Policy KL measures how far the player's distribution over legal moves is from this blend. Falling error may indicate stronger imitation even where the teacher's move loses.

## Forecasts saved before grading 10M on V59

| Assumption | 10M | 30M | 60M | 180M, extrapolated |
| --- | ---: | ---: | ---: | ---: |
| Prior V63 middle scenario | 0.1761 | 0.1418 | 0.1274 | 0.1121 |
| New curve approaching zero | 0.1748 | 0.1283 | 0.1056 | 0.0775 |
| New curve with a fitted floor | 0.1770 | 0.1407 | 0.1255 | 0.1092 |

The V63 10M entry is its observed five-seed value on an earlier training selection. The new curves were saved after observing the 10M archive diagnostics but before the new 10M policy comparison and games. The two new forecasts differ by only 0.0022 nats at 10M. Their gap grows to 0.0199 by 60M. The later points will be more informative.

The fitted floor was 0.0838 nats. The three-parameter curve has exactly three observations. Among 4,096 paired board resamples, 13 failed the floor constraints. The middle 95% of the remaining fits gave a floor of 0.0342 to 0.1129 and a 180M prediction of 0.0880 to 0.1257. These conditional ranges omit uncertainty about the curve shape, training seed and future data. The original [V63 predictions](rev2-laws.md) are separate. Neither calculation determines a rating or a ceiling on game score.
