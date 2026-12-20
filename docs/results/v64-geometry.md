# Speed and strength after two million positions

**Keep Book's current shape.** The fastest two variants lost over 800 full puzzle lines each. Even the closest challenger, 128 channels with four heads, lost 238 lines and scored 48.44% in direct play against the accelerated reference.

[Selection and training protocol](../training/v64-shapes.md) · [Regional model](../training/v64-hourglass.md) · [Scores and intervals](../../benchmarks/results/v64-geometry.json)

## Five accelerated fits

All five models trained from scratch on the same four 500,000-position blocks in the same order at seed 6411. Each received 3,908 BF16 updates with batched Muon, the Metal bias gradient, the 80/20 policy target and the archive value. Each chooses a move in one greedy network call. Every pairing used 96 development starts with both colors. Draws count half. Intervals resample four-ply opening families for games and individual cases for the other checks.

| Shape | Parameters | Student positions/s | With labels, relative speed | Policy KL ↓ | Puzzles / 10,000 | Wins / 256 | vs L1-long | vs Pawn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Book, 144 channels and 6 heads | 982,214 | 3,050 | 1.000× | 0.27341 | 6,479 | 172 | 19.27% | 36.46% |
| 128 channels and 4 heads | 965,430 | 3,669 | 1.124× | 0.29775 | 6,241 | 176 | 20.31% | 30.99% |
| 144 channels and 3 heads | 974,486 | 3,606 | 1.112× | 0.29814 | 6,222 | 169 | 19.27% | 31.77% |
| 192 channels and 3 heads | 999,966 | 4,692 | 1.296× | 0.37240 | 5,671 | 180 | 14.32% | 25.00% |
| 16 regions in the middle | 976,390 | 4,883 | 1.325× | 0.37939 | 5,641 | 160 | 12.76% | 21.09% |

Every player defended all 256 drawn endings. KL measures disagreement with the blend on 8,192 boards. Student time covers all update batches. The cost of the same teacher labels adds 347.7 seconds to each hypothetical standalone run. In practice all five reused the cache. The reference spent 655.7 seconds on updates and the 128-channel student spent 545.1 seconds. Saving 110.6 seconds reduces the combined time by 11.0%. These sequential fits have similar speed ratios to the [interleaved short trials](v64-shapes.md).

| Challenger vs accelerated Book | W / D / L | Score with 95% interval | Change in puzzle accuracy, points |
| --- | ---: | ---: | ---: |
| 128 channels and 4 heads | 44 / 98 / 50 | 48.44% [43.64, 53.83] | −2.38 [−3.10, −1.68] |
| 144 channels and 3 heads | 42 / 96 / 54 | 46.88% [42.29, 51.81] | −2.57 [−3.28, −1.85] |
| 192 channels and 3 heads | 28 / 93 / 71 | 38.80% [34.09, 44.05] | −8.08 [−8.88, −7.28] |
| 16 regions in the middle | 23 / 80 / 89 | 32.81% [27.46, 38.31] | −8.38 [−9.17, −7.58] |

The regional model also scored 35.42% [30.31, 40.95] against the 128-channel player. All 2,880 games finished. The narrow model and the three-head model at the original width had nearly identical error and tactical losses. The [next comparison](../training/v64-heads.md) increases head count within each width. A single seed at matched data cannot tell us whether longer training would reverse these rankings at equal compute.

## Does the accelerated recipe preserve strength?

**The accelerated reference scored 45.31% against ordinary 2M Book**. Its policy error was slightly lower and it solved 24 more puzzles. The difference in KL was −0.00267 [−0.00550, +0.00022]. It gained 3.39 points against Pawn [−3.61, +10.04] and lost 1.56 against L1-long [−7.24, +4.05]. All three intervals include zero. A head-to-head loss alongside those numbers is a reason to keep the ordinary trainer in the main series.

| Challenger vs ordinary Book | W / D / L | Score with 95% interval |
| --- | ---: | ---: |
| Accelerated reference | 36 / 102 / 54 | 45.31% [40.28, 49.75] |
| 128 channels and 4 heads | 38 / 91 / 63 | 43.49% [37.77, 48.67] |
| 144 channels and 3 heads | 54 / 87 / 51 | 50.78% [45.76, 55.77] |
| 192 channels and 3 heads | 35 / 77 / 80 | 38.28% [32.47, 43.67] |
| 16 regions in the middle | 34 / 62 / 96 | 33.85% [28.72, 39.41] |

The [ordinary comparison](../../benchmarks/results/v64-geometry-ordinary.json) adds 960 direct games, for 3,840 new games across the study. Its 3,264-game report includes 1,920 rival games from the first comparison and 384 from the [scaling study](v64-laws.md). The two references used identical initial weights and training order. This comparison changes both the optimizer batching and the Metal bias gradient. One trajectory per recipe gives no estimate of variation across seeds. Training rates also depend on power settings, so use the [paired speed tests](v64-speed.md) for the acceleration estimate.
