# Blunder at 5M positions

**Most of the gain comes from the policy target.** An ordinary two-pass Echo trained with 80% L1-long probabilities scored 63.67% against the matched archive-only player. The same target with 28 learned skip weights scored 64.32% against archive training. A separate, direct comparison with ordinary Echo is the test of those 28 weights.

[Trial order](../training/rev2-live.md) · [Replay instructions](../training/rev2-play.md) · [1M](../../benchmarks/results/v63-sweep-1m-screen.json) · [3M](../../benchmarks/results/v63-sweep-3m-screen.json) · [5M](../../benchmarks/results/v63-sweep-screen.json) · [Depth against archive on paired cases](../../benchmarks/results/v63-sweep-depth-over-archive.json)

## Same boards, different lessons

Twenty fits used 5M rows each, seeds 6351 and 6352, batch 512, 256 warmup steps, BF16 and 9,770 Muon updates. All used the archive value target. The five [architecture changes](../training/rev2-sprint.md) used the same 80% L1-long and 20% archive probabilities as ordinary Echo. Pure used only the L1 policy. Fade reduced L1 from 80% to zero between halfway and three quarters, using shard midpoints. Constant used 49.6% throughout to match its average. The [larger-teacher study](rev2-transfer.md) preceded this comparison.

Each cell below gives the percentage of match points from 384 games with both colors and two seeds. Every student selects one legal move in a single network call. The same 96 starts cover 49 four-ply opening families. The earliest columns use intermediate snapshots from the 5M schedule. The four rightmost opponents faced the finished 5M players. All 25,344 games finished, counting each match once.

| Player | Weights | Echo at 1M | Echo at 3M | Echo at 5M | Archive | Pawn | L1-long | Stockfish 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Echo | 469,142 | — | — | — | 63.67 | 38.80 | 20.57 | 60.29 |
| Archive | 469,142 | 32.68 | 38.41 | 36.33 | — | 26.56 | 14.32 | 47.14 |
| Constant | 469,142 | 44.01 | 48.31 | 45.83 | 58.07 | 32.68 | 19.66 | 52.47 |
| Depth mixing | 469,170 | 48.96 | 52.86 | 51.95 | 64.32 | 38.67 | 21.48 | 57.16 |
| Endpoints | 470,678 | 50.39 | 48.31 | 47.40 | 62.37 | 36.46 | 19.66 | 53.78 |
| Fade | 469,142 | 46.22 | 48.31 | 45.70 | 57.68 | 33.46 | 17.71 | 51.04 |
| Feedback | 470,422 | 48.96 | 52.99 | 50.26 | 63.15 | 32.16 | 20.44 | 53.65 |
| Pure | 469,142 | 53.52 | 53.65 | 50.65 | 60.16 | 37.11 | 23.83 | 58.07 |
| Registers | 469,718 | 51.17 | 54.30 | 53.39 | 63.41 | 38.93 | 23.05 | 56.64 |
| Reinjection | 469,238 | 48.05 | 48.70 | 48.96 | 61.33 | 36.59 | 21.09 | 56.64 |

The direct fade versus constant match ended at 49.87% for fade, with a 95% interval of 46.22–53.31%. Both lost clearly to the 80% blend at 5M. This weakens the case for reducing the teacher share so soon. It leaves open whether the timing of the reduction matters.

Pure led ordinary Echo at 1M and 3M. That edge shrank by 5M. Registers led on the small 5M screen. Feedback split sharply across seeds at 54.95% and 45.57% and lost 6.64 percentage points relative to Echo against Pawn. Early wins can disappear with more training or a different opponent.

Stockfish 19 had only 64 requested nodes per move. Depth mixing trailed Echo against that engine by 3.12 points, with a paired interval of −7.09 to +1.39. Against L1-long the change was +0.91 points, with an interval of −3.95 to +5.68. This screen shows no clear improvement against either. Every student remains well behind L1-long.

## Tactics, endgames and cost

These are familiar development checks. Loss is cross-entropy in nats against the archive policy on 8,192 boards. Lines count complete solutions on 10,000 public puzzles. Wins count conversions against tablebase replies on 256 winning four-piece starts. All twenty players held all 256 drawn starts, leaving that test unable to distinguish them.

| Player | Loss ↓ | Lines % | Wins % | Mean fit seconds |
| --- | ---: | ---: | ---: | ---: |
| Echo | 1.6432 | 66.59 | 65.04 | 447.6 |
| Archive | 1.7442 | 58.20 | 59.77 | 348.6 |
| Constant | 1.6755 | 63.30 | 60.55 | 349.6 |
| Depth mixing | 1.6356 | 67.31 | 71.29 | 636.5 |
| Endpoints | 1.6411 | 66.97 | 70.12 | 364.5 |
| Fade | 1.6837 | 63.07 | 60.35 | 386.7 |
| Feedback | 1.6445 | 66.36 | 65.62 | 492.6 |
| Pure | 1.6376 | 67.20 | 65.82 | 350.1 |
| Registers | 1.6405 | 65.96 | 68.75 | 422.9 |
| Reinjection | 1.6417 | 66.93 | 66.60 | 370.4 |

Against archive training, depth mixing improved complete solutions by 9.10 percentage points and conversion by 11.52. Against the same blend in ordinary Echo the gains were 0.71 points on puzzles (95% interval +0.23 to +1.18) and 6.25 points on wins (+1.17 to +11.33). Both seeds improved on both. A [separate check](rev2-depth.md) measured how the fitted models use the extra paths.

The 100M total training visits took 2,261 seconds of wall time on two B200s. Both seeds of each experiment shared a GPU. The fleet metered $9.23 excluding earlier pilots and label generation. Fit time includes evaluation and input handling. Compilation, caching and concurrent work affect these numbers. Even with just 28 new weights, depth mixing took substantially longer per fit than ordinary Echo here.

All intervals condition on the fitted seeds. Paired resampling keeps both colors and both seeds together within each opening family, or both seeds within each test case. We tried many related alternatives, so these comparisons are exploratory. The [promotion rules](../training/rev2.md#what-qualifies) use new players and sealed tests.

## Does a 5M player beat the older 10M Blunder?

Yes, on the [128 V61 development starts](../../benchmarks/results/v63-sweep-v27.json). Each of the four students scored above 50% with both seeds against the same V27 Blunder checkpoint. Each score covers 512 games, with intervals resampling starts. The opponent used 469,142 weights, 10M positions and seed 2701. This [historical comparison](../training/rev2-cost-checks.md#independent-5m-leaders) changes the training order and target, and excludes the cost of obtaining the new labels. The older player's full 61M release remains a separate test.

| Player | Seed 6351 | Seed 6352 | Pooled | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Echo | 61.52% | 61.72% | 61.62% | 58.69–64.55% |
| Depth mixing | 57.62% | 63.87% | 60.74% | 57.62–63.87% |
| Registers | 58.98% | 60.55% | 59.77% | 56.93–62.60% |
| Pure | 61.72% | 60.16% | 60.94% | 58.01–63.87% |

## What held up on 320 different opening families?

**Depth mixing was the only design with a clear second result over ordinary Echo.** Each [retest](../../benchmarks/results/v63-top-extra.json) used the same two trained pairs, with both colors on 320 new families. The [generator](../../benchmarks/data/rev2_extra.py) checked approximate equality at two engine budgets. Avoiding earlier opening families pushed this sample toward unusual lines. It tests the same players on different positions. The 10M test also changes the training seeds and horizon.

| First player vs second | Seed 6351 | Seed 6352 | Pooled | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Depth mixing vs Echo | 54.14% | 51.41% | 52.77% | 50.82–54.69% |
| Registers vs Echo | 50.62% | 49.77% | 50.20% | 48.32–52.07% |
| Pure vs Echo | 49.61% | 51.88% | 50.74% | 48.79–52.66% |
| Depth mixing vs registers | 53.20% | 50.70% | 51.95% | 50.16–53.75% |
| Depth mixing vs pure | 53.20% | 49.45% | 51.33% | 49.41–53.20% |

Pure remained competitive. Its direct game against depth mixing split by seed, and it scored highest against Pawn. Registers lost the advantage that made it look strongest on the first 96 starts. All six intervals for changes against the fixed rivals include zero. The table gives score percentages with paired differences against ordinary Echo in percentage points.

| Player | Pawn | Change with 95% interval | L1-long | Change with 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Echo | 35.90 | — | 21.72 | — |
| Depth mixing | 36.64 | +0.74 (−1.80 to +3.28) | 22.58 | +0.86 (−1.41 to +3.12) |
| Registers | 37.34 | +1.45 (−1.17 to +3.99) | 21.99 | +0.27 (−1.80 to +2.38) |
| Pure | 37.58 | +1.68 (−0.90 to +4.30) | 21.48 | −0.23 (−2.46 to +2.03) |

All 16,640 games finished. Each direct match and each matchup with a fixed rival accounts for 1,280 games, with shared comparisons counted once.

## Which design goes to 10M?

Take depth mixing forward with the same 80% L1-long policy, 20% archive policy and archive value. The direct retest favored it at both seeds. It improved puzzle lines and win conversion with the same teacher. Its [single-decision CPU timing](../../benchmarks/results/v63-sweep-latency.json) averaged 2.479 ms across the two seed medians against 2.288 ms for the matched Echo, an 8.35% cost. Registers added 4.52% and pure distillation changed latency by less than 0.01%. Each seed used three passes over 384 shuffled positions, alternating which model moved first.

Leave the extra regret loss out. In the L1 study it scored 52.21% against shuffled regret and 47.92% against ordinary Echo. It needed to beat both. The BT4 regret comparison remains a separate diagnostic.

This shortlist was fixed before using the second 96-start development set. Compare depth mixing, ordinary 80% Echo and archive Echo at both Blunder and Book. Use the [two-size decision rule](../training/rev2-live.md#choosing-a-common-recipe-at-10m) before choosing a single recipe for confirmation.
