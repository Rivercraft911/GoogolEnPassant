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

The V63 10M entry is its observed five-seed value on an earlier training selection. The new curves were saved after observing the 10M archive diagnostics but before the new 10M policy comparison and games. The two new forecasts differ by only 0.0022 nats at 10M. Their gap grows to 0.0199 by 60M.

The fitted floor was 0.0838 nats. The three-parameter curve has exactly three observations. Among 4,096 paired board resamples, 13 failed the floor constraints. The middle 95% of the remaining fits gave a floor of 0.0342 to 0.1129 and a 180M prediction of 0.0880 to 0.1257. These conditional ranges omit uncertainty about the curve shape, training seed and future data. The original [V63 predictions](rev2-laws.md) are separate. Neither calculation determines a rating or a ceiling on game score.

## Do the early gains transfer to games?

The 8M Book scored **62.2%** against the 2M player, winning 74, drawing 91 and losing 27. The opening-family interval was 57.8–66.8%. Against the 4M player it scored **54.2%** with 52 wins, 104 draws and 36 losses. The interval of 49.1–59.9% includes an even match.

| Budget | vs L1-long | vs Pawn |
| --- | ---: | ---: |
| 2M | 20.8% (16.9–25.5) | 33.1% (28.1–38.1) |
| 4M | 22.7% (18.6–27.2) | 42.2% (36.7–47.6) |
| 8M | 28.9% (25.3–32.3) | 47.1% (42.8–52.0) |

All [1,536 development games](../../benchmarks/results/v64-early-games.json) completed. Each pairing uses both colors on the same 96 opening histories. The intervals resample 50 families. Pairing results across budgets, the 8M player gained 8.1 percentage points against L1-long over 2M (1.7 to 13.8) and 14.1 against Pawn (8.3 to 21.2). The training data budget changed. These results do not demonstrate an improvement in training method.

### Match forecasts frozen before the 10M games

| Rule fitted at 2M to 8M | 10M L1-long / Pawn | 30M L1-long / Pawn | 60M L1-long / Pawn |
| --- | ---: | ---: | ---: |
| Flat at 8M | 28.9 / 47.1 | 28.9 / 47.1 | 28.9 / 47.1 |
| Steady log-odds gain per doubling | 29.7 / 50.3 | 37.3 / 61.7 | 42.4 / 68.4 |
| Log odds from zero-floor policy KL | 29.1 / 49.6 | 33.7 / 57.3 | 36.1 / 60.9 |
| Log odds from fitted-floor policy KL | 28.8 / 49.2 | 32.4 / 55.3 | 34.0 / 57.7 |

These percentages come from [three early observations per rival](../training/v64-forks.md#predict-match-scores-before-playing-the-10m-games). For example, extending the per-doubling trend to 60M predicts a score against L1-long of 42.4%, with a 28.2–56.8% opening-family interval. The trend is uncertain even before allowing for seed variation. No forecast implies a human rating.

## First check at 10M

The [10M evaluation](../../benchmarks/results/v64-laws.json) gave a policy KL of **0.17762**. The fitted-floor forecast missed by 0.00058 nats and the zero-floor forecast by 0.00277. Both are inside their conditional ranges. The prior V63 average was 0.17612. A small difference on one seed cannot settle the question of an error floor.

| Opponent | Wins / draws / losses | Score | 95% interval | Change from 8M | Change from 2M |
| --- | ---: | ---: | ---: | ---: | ---: |
| L1-long | 22 / 81 / 89 | 32.55% | 28.32–37.14% | +3.65 pp (−1.61 to +9.12) | +11.72 pp (+5.24 to +17.90) |
| Pawn | 38 / 107 / 47 | 47.66% | 42.57–52.82% | +0.52 pp (−5.94 to +6.25) | +14.58 pp (+9.07 to +20.22) |

Changes are percentage points within the same openings. Both 2M to 10M changes are clear on this panel. Both 8M to 10M changes are uncertain. The original five-seed V63 scores were 32.45% against L1-long and 49.69% against Pawn. The early game forecasts underestimated the actual score against L1-long by 2.9 to 3.7 points. For Pawn the largest absolute miss was 2.6 points.

On the separate public development checks, Book solved **7,297 of 10,000** full puzzle lines, converted **200 of 256** won endings and saved **256 of 256** draws. These are familiar panels. No reserved games, puzzles or endings were used.

Across the 2M, 4M, 8M and 10M schedules the optimizer processed 13.5M visits in 88.1 minutes, excluding I/O, checks and grading. The shared trajectory saved 10.5M of 24M visits, or **43.75%**. The original teacher took 31.3 minutes for the cached 10M distinct labels. Throughput varied with process priority and battery load.

The [rolling forecasts](v64-refit.md) include the 10M result and preserve each earlier estimate for comparison on later schedules.

## 30M result

Book's measured policy KL was **0.14545**, down 18.11% from 10M. It picked the blend's favorite on 71.30% of the development boards and L1-long's favorite on 79.42%. The original 2M–8M fit underestimated error by 0.00475 nats with a fitted floor and 0.01711 nats at zero floor. The V63 middle estimate missed by 0.00366. A fitted floor has predicted policy error better so far. It remains uncertain how much further this particular player can improve.

| Opponent | Wins / draws / losses | Match points | 95% interval | Change from 10M |
| --- | ---: | ---: | ---: | ---: |
| 10M Book | 63 / 91 / 38 | 56.51% | 51.33–62.50% | |
| L1-long | 24 / 91 / 77 | 36.20% | 33.04–39.84% | +3.65 pp (−2.01 to +9.12) |
| Pawn | 56 / 96 / 40 | 54.17% | 48.42–60.68% | +6.51 pp (+0.26 to +13.99) |

All 576 new games finished. In these paired games the improvement against Pawn narrowly excludes zero. The absolute score against Pawn still includes parity. Against L1-long, the observed gain falls inside the noise of 50 opening families. For the original game predictions the closest fit against L1-long was the per-doubling estimate of 37.29%. Against Pawn it was the fitted-floor estimate of 55.25%.

The direct gain clears the numerical 55% threshold in this development sample. Here we tripled the budget, kept the recipe fixed, reused earlier training and played familiar starts. A promotion requires the [matched comparison and independent confirmation](../training/v64-local.md#decision).

The five finished players used 36M optimizer visits and 30M labels. The optimizer took 271.6 minutes across the five schedules. Teacher inference accounted for 95.4 minutes of 108.7 minutes of input preparation. These are sums of recorded stage times. They exclude pauses, validation, games and other research runs. The [execution log](v64-speed.md#power-and-student-throughput-during-the-30m-fit) records the change in process priority.

## 60M result

Policy KL reached **0.13322 nats**, down 8.40% from 30M. The previous two full doublings at 2M and 4M lowered KL by 18.65% and 16.79%. The local exponent of 0.127 for the latest doubling measures the change in total KL, including any remaining floor. Book picked the blended favorite 72.58% of the time and L1-long’s favorite 80.98%.

The [frozen forecasts](../../benchmarks/results/v64-laws.json) from 2M, 4M and 8M underestimated 60M error by 0.00776 with a fitted floor and 0.02763 with a zero floor. The original V63 middle estimate missed by 0.00582. The [updated forecast at 30M](v64-refit.md) came much closer, missing by 0.00090 with a fitted floor.

| Opponent | Wins / draws / losses | Score | 95% interval | Change vs 30M on same starts |
| --- | ---: | ---: | ---: | ---: |
| L1-long | 27 / 95 / 70 | 38.80% | 34.88–42.86% | +2.60 pp (−2.44 to +7.29) |
| Pawn | 69 / 92 / 31 | 59.90% | 55.56–65.14% | +5.73 pp (+0.77 to +11.15) |
| 10M Book | 55 / 106 / 31 | 56.25% | 52.21–60.60% | |
| 30M Book | 40 / 110 / 42 | 49.48% | 45.47–53.85% | |

All 768 new games finished. Across the original 50 opening families, the 60M player pulled ahead of Pawn and 10M Book. It scored about evenly against 30M Book. The two measurements against L1-long are consistent with a small decline or a substantial improvement. See the [larger opening sets](v64-suites.md) and [teacher misses](v64-recovery.md) for separate checks. Each point uses a single, shared trajectory.

The six schedules consumed 73.5M visits, saving 40.5M of 114M independent visits. Optimizer time totaled 8.43 hours. Input preparation took an additional 3.59 hours including 3.11 hours of teacher inference. These numbers exclude restarts, verification, grading and other studies. The final 37.5M new visits took 3.90 optimizer hours with [one lower-power interval](v64-speed.md#charging-while-training-book).
