# Echo learns from competing moves

**The teacher can pick the stronger move. Echo absorbed little of that advantage.** On 356 clear two-move choices the stronger teacher got 332 right, compared with 183 for Echo. With the larger policy update, the distilled student averaged 185.3. Echo still has 469,142 parameters and makes its move without search.

The best case for the next experiment is to increase the number of different positions that teach the student what happens after a move. The board-value model trained on 197,809 pairs, but the student received direct comparisons on only 1,023. It changed its preference on an average of 29 of the 1,023 reserved pairs. The teacher changed it on 464.

## Long training run at 8 million positions

All seven local checkpoints were evaluated at the same training count. The Pawn rows are local reproductions. Ordinary agreement uses 32,768 development boards. Hard puzzles are rated 1600+ and expert puzzles are the 2000+ subset. A solve requires every move in the line.

| Local checkpoint | Parameters | Ordinary agreement | Solves / 10,000 | Hard / 3,778 | Expert / 1,855 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reply | 906,363 | 49.01% | 6,105 | 1,226 | 368 |
| Workspace | 944,730 | 49.06% | 6,083 | 1,229 | 373 |
| Compact | 531,258 | 48.41% | 5,890 | 1,185 | 361 |
| Pawn, legal-move loss | 942,057 | 47.93% | 5,809 | 1,111 | 327 |
| CompactReply | 469,851 | 48.11% | 5,768 | 1,129 | 327 |
| Echo | 469,142 | 48.38% | 5,760 | 1,121 | 323 |
| Pawn, full loss | 942,057 | 47.53% | 5,665 | 1,080 | 305 |

## How strong is the teacher?

We started with disagreements where CompactReply’s pick was already among Echo’s top eight. Each proposal was played on the board. A shared value model learned from 395,618 resulting positions, using features such as material, attacks and mobility. We fitted adjustments to [Stockfish 19](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) evaluations on 1,022 separate training pairs. Short search requested 128 nodes per resulting board. Longer search requested 2,048 nodes per forced choice.

A separate 8,192-node search scored both options on 1,023 reserved positions. The clear subset contains the 356 pairs with an estimated game score gap of at least 0.05. Agreement measures which of the two moves the deeper search preferred. Gap error is the root mean square error in the predicted score difference across all 1,023 pairs. Lower is better. Exact ties pick Echo’s move.

| Selector | Clear choices / 356 | Agreement | Gap error | Played points per 100 vs Echo |
| --- | ---: | ---: | ---: | ---: |
| Original Echo | 183 | 51.4% | N/A | +0.00 (+0.00 to +0.00) |
| Learned board value alone | 177 | 49.7% | 0.236 | -0.59 (-3.52 to +2.25) |
| Short search alone | 274 | 77.0% | 0.221 | -0.10 (-3.12 to +2.73) |
| Short search + learned correction | 269 | 75.6% | 0.190 | +0.10 (-3.03 to +3.12) |
| Longer search alone | 331 | 93.0% | 0.112 | +0.10 (-2.83 to +2.93) |
| Longer search + learned correction | 332 | 93.3% | 0.106 | +0.29 (-2.83 to +3.32) |

The stronger correction improved the gap estimates. It added one correct choice over the same search alone, with a paired 95% interval of −5 to +8. The choice benchmark and search features use the same engine family. Neither the 93.3% agreement nor the played points measure puzzle accuracy or Elo.

## What transferred into Echo?

We trained 39 students from one frozen 10M Echo checkpoint. The smaller update adjusts only the last move scorer. The larger update includes move projections and the mechanism for reading candidate replies. All 39 reloaded using the original Echo architecture and matched the evaluation implementation on 128 positions each. No student requires the teacher, engine or rollout data at inference.

Each row averages three matched training orders. Replay uses archived move targets on 12,283 ordinary boards, 3,072 expert first moves and 1,023 disagreement positions. We mix 25% of each target with 75% of Echo’s original policy. The two rows without replay labels keep the original policy as the only anchor. All arms use 128 AdamW updates. Deep labels use an 8,192-node budget on the student training pairs only. When combined with the learned teacher, the teacher contributes 35% of the score difference and deep labels 65%. The game outcomes enter as a separate, smaller loss.

| Training signals | Weights updated | Clear / 356 | All / 10,000 | Hard / 3,778 | Extra expert / 2,048 | Ordinary / 32,768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Echo | 0 | 183 | 6,290 | 1,342 | 468 | 16,423 |
| Replay control | 4,160 | 186 | 6,362.7 | 1,354 | 473 | 16,421 |
| 128-node teacher | 4,160 | 186 | 6,349.7 | 1,357.3 | 474.7 | 16,419.7 |
| Game outcomes | 4,160 | 186 | 6,358 | 1,354.7 | 472.7 | 16,416.7 |
| Shuffled outcomes | 4,160 | 186 | 6,360.7 | 1,354.7 | 473 | 16,414.7 |
| 128-node teacher + games | 4,160 | 186.3 | 6,347 | 1,355.3 | 473.3 | 16,418.3 |
| 8,192-node labels | 4,160 | 183.3 | 6,342.3 | 1,351 | 471 | 16,416.3 |
| 128-node teacher + deep labels | 4,160 | 183.7 | 6,345 | 1,353.3 | 472 | 16,416.3 |
| 128-node teacher + deep labels + games | 4,160 | 184.3 | 6,343.3 | 1,353.7 | 472.7 | 16,416.7 |
| Same without replay labels | 4,160 | 184.7 | 6,275 | 1,334.7 | 469.7 | 16,437.7 |
| Replay control | 33,312 | 185.3 | 6,362.3 | 1,354.7 | 474.3 | 16,415.3 |
| 2,048-node teacher | 33,312 | 184.7 | 6,349.7 | 1,349.7 | 470.7 | 16,419.7 |
| 2,048-node teacher + deep labels + games | 33,312 | 185.3 | 6,351 | 1,350.7 | 471.3 | 16,421.3 |
| Same without replay labels | 33,312 | 185 | 6,276.7 | 1,332.7 | 465.3 | 16,439.3 |

The extra expert panel comes from separate 2000+ games. These development panels have informed previous decisions. The reserved move pairs are separate from this adaptation and came from earlier pretraining data. We did not use the blind split for these experiments.

### Paired differences

Positive counts favor the first named method. Parentheses show 95% intervals from 20,000 bootstrap draws across items after averaging the seed differences on each item. These intervals omit backbone-seed variation and multiple-testing corrections.

| Comparison | Clear choices | All solves | Hard solves | Ordinary hits |
| --- | ---: | ---: | ---: | ---: |
| Larger update vs original Echo | +2.3 (-3.3 to +8.0) | +61.0 (+42.0 to +80.0) | +8.7 (-3.3 to +21.0) | -1.7 (-28.7 to +25.7) |
| Larger update vs its replay control | -0.0 (-3.7 to +4.0) | -11.3 (-21.3 to -1.3) | -4.0 (-10.3 to +2.0) | +6.0 (-11.3 to +23.3) |
| Smaller update with teacher and games vs its replay control | +0.3 (-2.0 to +3.0) | -15.7 (-24.7 to -7.0) | +1.3 (-4.3 to +7.3) | -2.7 (-15.7 to +10.7) |
| Real vs shuffled outcomes | +0.0 (-1.0 to +1.0) | -2.7 (-7.0 to +1.3) | +0.0 (-3.0 to +3.0) | +2.0 (-4.7 to +8.7) |

## Self-play

We played 4,096 new training games from 512 different starting positions, half with a large engine margin and half with a smaller one. We forced each proposal, then used Echo for the original mover against Echo or CompactReply with two matched random continuations. All 222,316 plies replayed legally. All games ended naturally. The results favored one move on 408 boards. Adding the previous batch gave 5,120 training games on 640 boards, including 504 nonzero preferences.

The played-points column above comes from a further **1,024 evaluation-only games** on 128 reserved positions. This test compares first-move choices with a fixed continuation policy. It does not pit the trained students against each other. The game evidence is still too noisy to name a winner.

**Decision.** Keep the original Echo as the reference. First increase distinct training disagreements and check whether held-out choices improve over matched replay. Require progress there before investing in a longer post-training run.

[Benchmark results](../../benchmarks/results/v19-consequences.json)

[Back to results](../README.md#results)
