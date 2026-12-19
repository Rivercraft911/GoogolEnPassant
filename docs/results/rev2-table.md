# Rev 2 experiment results

**The most reliable gain came from giving the network a probability for every legal move.** Only 2.12 of 30.19 legal moves had an archive score on the first million boards. Scrambling the teacher probabilities among the other moves cost the student nearly 14 match points per hundred against the intact blend. The ranking among those moves matters.

[Pretraining decision](rev2-checkpoint.md) · [10M results](rev2-replication.md) · [5M results](rev2-sweep.md) · [Match protocol](../training/rev2-play.md) · [Independent test](../training/rev2-confirmation.md)

Game scores count a win as one point and a draw as half. Each row names the opponent or measurement. Comparisons on different openings or at different training budgets answer different questions. All students choose one legal move in a single network call with no search. The ordinary **blend** uses 80% L1-long policy and 20% archive policy. It keeps the archive value target.

## Independent 10M matches

[Both sizes passed](rev2-confirmation.md). Each row uses 1,536 games against matched archive training. The last two columns measure changes in percentage points on independent tests. Every player held every drawn start.

| Player | Weights | Match score | 95% interval | Complete puzzles | Wins converted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blunder | 469,142 | **59.90%** | 58.20–61.59% | +6.69 | +10.81 |
| Book | 982,214 | **61.20%** | 59.67–62.76% | +8.21 | +16.02 |

Against their own V1 releases, 10M Blunder scored 49.61% against a 61M player and 10M Book scored 53.03% against a 30M player. The first result includes 50% in its interval. Book's result against Pawn also includes 50%. Both players trail L1-long.

The [4,032 timed games](rev2-strength.md) provide a second comparison. Against three Stockfish 19 settings at 50 ms per move, Book scored 72.66%, Blunder 63.37%, Pawn 73.18% and L1-long 85.50%. The corresponding engine ratings apply to this test only.

| 10M blend | V1 release | Pawn | L1-long | Stockfish 19, 64 nodes | Stockfish 19, 1,024 nodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Blunder](rev2-confirmation.md#how-strong-is-blunder-against-other-players) | 49.61% | 41.34% | 24.93% | 60.03% | 27.08–27.28% |
| [Book](rev2-confirmation.md#how-strong-is-book-against-other-players) | 53.03% | 50.49% | 33.14% | 66.63% | 32.71–32.91% |

## Does the larger player gain more from training?

The [finished schedules](rev2-laws.md) give Book 15.36% against L1-long at 1M and 32.45% at 10M. Blunder went from 11.98% to 25.16%. This comparison uses five 10M seeds per size, including earlier development runs. Only one Book completed an independent 1M schedule.

In [9,216 development games](rev2-size.md), Book scored 57.24%, 56.93% and 58.33% directly against Blunder at 1M, 5M and 10M visits respectively. Its change from 1M to 10M was +1.09 percentage points (95% interval −1.12 to +3.31). Against the same Pawn, both sizes gained more than eight points in the final doubling.

At the same 10M visits, Blunder scored [50.39% against a second pass over 5M boards](rev2-scaling.md) (95% interval 48.85–51.95%). Fresh examples improved complete puzzles by 0.50 percentage points.

At 9,882,134 weights, [Holy Hell](rev2-size.md#does-the-training-recipe-transfer-to-holy-hell) scored **64.06%** against its matched archive control (59.96–67.97%) and solved 1,028 more of 10,000 public puzzle lines. This was a one-seed development comparison after a complete 1M schedule.

In [full 1M schedules](rev2-size.md#three-sizes-after-a-full-1m-schedule), Holy Hell scored 56.02% against Book, and Book scored 56.33% against Blunder. On a second set of starts the finished 10M Books scored **68.49%** against 1M Holy Hell (66.16–71.00%). We have no matched 10M result for Holy Hell.

## Should Echo use more passes at inference?

Keep two passes. In [11,520 games](rev2-passes.md), a third pass scored 44.64% for Book and 40.47% for Blunder against two passes with identical weights. Four passes scored 32.76% and 26.95%. Both players also solved fewer puzzles and converted fewer winning endings at one, three or four passes.

When we [trained with a third pass](rev2-passes.md#what-if-the-third-pass-is-part-of-training) for 1M visits, Book scored 52.73% (50.23–55.23%) and Blunder 51.48% (48.75–54.14%) against matched two-pass controls. Each comparison used 640 games at one training seed.

## Which results held up at 10M?

The [two-seed development comparison](rev2-replication.md) chose ordinary Echo with the 80/20 policy blend. Each match used 384 games on the same 96 starts. The last two columns use familiar development cases. The [separate confirmation](../training/rev2-confirmation.md) compares only blend and archive with three fresh seeds and different openings at each size.

| Player | Weights | vs archive | vs blend | vs Pawn | vs L1-long | Puzzle lines | Wins converted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blunder archive | 469,142 | — | 38.80% | 29.30% | 16.67% | 62.41% | 60.35% |
| Blunder blend | 469,142 | **61.20%** | — | 40.76% | 24.87% | 69.55% | 76.17% |
| Blunder depth | 469,170 | 60.94% | 47.53% | 43.62% | 26.43% | 69.68% | 68.16% |
| Book archive | 982,214 | — | 40.49% | 40.76% | 21.61% | 66.54% | 64.84% |
| Book blend | 982,214 | **59.51%** | — | 49.22% | 29.82% | 73.25% | 79.30% |
| Book depth | 982,242 | 61.98% | 52.99% | 50.65% | 35.03% | 73.62% | 77.54% |

Against their own 5M checkpoints, blended Blunder scored 58.20% and blended Book scored 60.03%. Both gained 4.82 percentage points against L1-long. The [data plan](../training/rev2-scaling.md) separates the benefit of more training from the benefit of more distinct boards.

## What changed in training?

| Trial | Outcome | Interpretation |
| --- | --- | --- |
| [Warmup at 250K](rev2-development.md#why-the-controls-matter) | Blend scored 88.1% against a weak archive fit. Extending warmup cut that fit's loss from 2.501 to 2.090. | Discard the inflated early comparison. |
| [Blend and pure L1 at 1M](rev2-development.md) | 64.4% and 65.5% against matched archive training. | Both transferred quickly. |
| [Shuffle probabilities on unscored moves](rev2-development.md#games-on-the-development-openings) | 36.0% against blend at 1M, with the same target entropy. | The useful information includes which moves deserve credit. |
| [Redistribute among scored moves](../../benchmarks/results/v61-development.json) | 46.9% against blend, 44.9% against pure L1 at 1M. | Leave the original probabilities intact. |
| [Larger teacher](rev2-teacher.md) | BT4 gained 0.48 expected points per 100 decisions over L1-long on 2,048 boards judged by Stockfish. | BT4 chose better moves on this panel. |
| [Teacher puzzles and endings](rev2-confirmation.md#can-the-larger-teacher-finish-the-game) | BT4 solved 87.46% of 8,192 lines to L1-long's 64.10% and converted 99.51% of 1,024 wins to 96.29%. | BT4's advantage held over complete lines and games. |
| [Larger teacher's student](rev2-transfer.md) | At 5M the BT4 student scored 44.8% against the L1 student in 1,280 games. | L1 transferred better at this budget. |
| [Older Blunder](rev2-sweep.md#does-a-5m-player-beat-the-older-10m-blunder) | At 5M the blend scored 61.6% against V27 at 10M. | Teacher labels cost extra. The shuffle order also changed. |
| [Reduce the teacher share](rev2-sweep.md) | Fading scored 45.7% and constant 49.6% teacher scored 45.8% against blend. | Both gave up too much at 5M. |
| [Use only the L1 policy](rev2-sweep.md) | 50.7% against blend on 320 other families at 5M. | The clear 1M advantage did not persist. |
| [Predict the cost of bad moves](rev2-regret.md) | At 5M real penalties scored 47.9% against ordinary blend and 52.2% against shuffled penalties. | The extra L1 loss needed to beat both controls. |

## What changed in the network?

The [5M sweep](rev2-sweep.md) matched data, batch, update count and training order at two seeds. The [retest](../../benchmarks/results/v63-top-extra.json) used those same players on new openings. All game scores below are against the ordinary blend.

| Architecture | 1M or pilot | 5M screen | 5M retest |
| --- | --- | ---: | ---: |
| [Third shared pass](rev2-development.md#what-about-architecture) | 49.5% with the early schedule. Decisions took 4.36 vs 3.20 ms. | — | — |
| [Centered move comparison](rev2-development.md#what-about-architecture) | 49.8% | — | — |
| [Allow heads to skip attention](../../benchmarks/results/v61-development.json) | At 65,536 boards the loss gain of 0.0056 nats missed the 0.010 threshold. | — | — |
| [Opposite-piece lookup](rev2-development.md#what-about-architecture) | 48.4%. Its perpendicular control scored 49.9%. | — | — |
| First-pass feedback | 51.0% | 50.3% | — |
| Move endpoints | 50.4% | 47.4% | — |
| Reinject the board | 48.1% | 49.0% | — |
| Registers | 51.2% | 53.4% | 50.2% |
| [Depth mixing](rev2-depth.md) | 49.0% | 52.0% | 52.8% |

The early feedback, lookup and centered rows use the [original 1M trial](rev2-development.md). The last four 1M results use snapshots from the 5M schedule. Depth mixing adds 28 learned scalars. Removing its links from intermediate states after fitting changed 32.1% of chosen moves. On the 5M CPU timing panel it took 8.35% longer per decision.

## Do consequences help?

| Test | Result | Interpretation |
| --- | --- | --- |
| [Disagreements with L1-long](rev2-question.md) | On 7,034 decisions, four finishes gained 2.14 points per hundred over Blunder and lost 0.16 to L1-long. | On 543 further late decisions, keeping L1-long on ties changed the score by −0.07 points (95% interval −0.55 to +0.45). |
| [Fit the disagreements](rev2-question.md#did-the-update-make-blunder-stronger) | In a 9,984-game study, the outcome update scored 49.09% against its parent and 24.48% against L1-long. | Its score against L1-long changed by −0.26 points (95% interval −1.80 to +1.26). Keep the parent. |
| [Check self-play decisions](rev2-selfplay.md) | When two repeats preferred one move, the remaining pair agreed 41.81% of the time. | The pre-move value reduced squared outcome error by 47.94% compared with predicting a draw on 58,188 turns. Playing strength after an update remains untested. |
| [Pick one of two moves](rev2-consequences.md) | Four finishes gained 0.034 points per 100 decisions over Blunder. The value after one reply gained 0.509. | One reply gave a clearer preference than the noisy final scores. |
| [Fit those preferences](rev2-consequences.md#then-play-freely) | At 4,096 examples, one reply scored 52.8% against the parent. Eight plies and terminal scores each reached 51.5%. | Reversed labels left the effect uncertain. |
| [Train on later decisions](rev2-returns.md) | Correct and shuffled outcomes each scored 269.5 out of 512 against the parent. | No evidence the real outcomes caused the gain. |
| [Forecast the board after a reply](rev2-forecast.md) | With the higher learning rate, Blunder scored 50.0% and Book 49.4% against the parent. | Better forecasts failed to improve unrestricted play. |
| [Exact four-piece targets](rev2-consequences.md#give-exact-credit-in-endgames) | Credit for any winning move converted 189 of 256 vs 180 for equal credit and 187 for the frozen parent. | Little evidence of improvement over the parent. |
| [Queen finish replay](finish-replay.md) | Blunder converted 36 of 64 vs 36 for ordinary replay. Book averaged 43.5 vs 39.5. | The Book improvement remained uncertain. |
| [Shortest forced mate](queen-distance.md) | Blunder averaged 108 of 128 pawn wins vs 98.5 with ordinary replay. Book missed its threshold. | A useful local gain. Blunder scored only 50.5% against the parent in ordinary games. |

## How fast did the GPU trials run?

| [Test](rev2-cuda.md) | Measurement | Decision |
| --- | --- | --- |
| Hardware pilots | H100 generated 500K labels in 69.1 seconds. B200 trained Blunder at 21.5K boards/s and Book at 20.3K. A100 timed out. | H100 for BT4 labels and B200 for student fits. |
| Share a B200 between two seeds | Blunder throughput rose 38% and 45%. Book gained 19% and 8%. | Share Blunder runs. Keep Book sequential. |
| Relative-position kernel and batched Muon | Warmed update time fell 23%. Complete fits missed speed or quality thresholds. | Keep the standard math. |
| Tune MLX graph limits | The largest median saving was 3.5%. | Keep defaults. |
| Capture the full update | The second 500K trials ran 1.36× faster on Blunder and 1.07× on Book. | Test longer runs before changing the worker. |
| Change graph operators | Native BF16 operations with expanded bias saved time in both repeats at each size. | Compare the resulting graph directly with shared MLX. |
| Two full 5M fits | Graph throughput rose 6.9%. Its students scored 49.7% against the MLX players. | Keep shared MLX. The required gain was 10%. |
