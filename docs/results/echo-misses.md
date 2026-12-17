# Where Echo loses hard puzzles

**The biggest loss is the first move.** Echo at 10M training positions solved 1,342 of 3,778 public ChessBench puzzles rated 1600 or higher. Of the 2,436 misses, 1,558 began on the first move and 878 came after a correct start. The second decision alone accounts for 635 of those later misses. The counts refer to the solver's turns.

| Rating | Puzzles | First move right | Whole line right | Missed immediately | Missed later |
| --- | ---: | ---: | ---: | ---: | ---: |
| Below 1600 | 6,222 | 5,205 | 4,948 | 1,017 | 257 |
| 1600–1999 | 1,923 | 1,216 | 932 | 707 | 284 |
| 2000+ | 1,855 | 1,004 | 410 | 851 | 594 |
| 1600+ combined | 3,778 | 2,220 | 1,342 | 1,558 | 878 |

Released Pawn, trained on about 180M positions, started 2,546 hard lines correctly and finished 1,812. It is an external reference. Our 10M CompactReply started 2,191 and finished 1,290. Public puzzle results are useful for diagnosis and have influenced experiments.

## What the misses tell us

- **Both stages matter.** Following the prescribed positions even after an error, Echo missed only the first move on 1,062 hard lines, only later moves on 878, and both on 496. Fixing every first move in isolation would therefore yield at most 2,404 solves with the remaining predictions frozen.
- **Length explains part of the difficulty.** Standardizing both groups to the same two-, three- and four-choice distribution leaves a 30.21 percentage point gap in completion, with 19.10 points due to first errors and 11.11 to additional later failures. On three-choice hard lines the individual choices were correct 57%, 71% and 85% of the time on the given solution positions. The model reads each board independently. These figures do not show a memory failure.
- **Quiet moves hurt.** For 1600+ first moves, Echo missed 48.94% when the target gave no check and made no capture, 39.30% on checks and 33.62% on nonchecking captures. At 2000+, 249 of the 752 quiet first choices were missing from the top two. The largest absolute gap to released Pawn was on checking targets. A general bias against checks would be hard to justify.
- **The correct move is often nearby.** 912 hard puzzles had exactly one mistake with the accepted move second. This happened on the first move 493 times and later 419 times. Perfect selection among Echo's current top two on every turn could solve at most 2,459 hard lines (65.1%). Four candidates cover 3,264 (86.4%). Seven cover 3,574, still below the 3,590 needed for 95%. Eight cover 3,627. These are retrospective upper bounds. Improving the underlying rankings can raise them.

## Learning from expert positions

An experimental scorer adds 1,864 trainable weights to the frozen 469,142-parameter Echo. It learns to connect two square-attention maps for each candidate and can adjust every legal move without playing out a tree. The result is **471,006 parameters**, below half of Pawn's 942,057. The initial correction is zero. No branch was promoted.

The pilot used a prefix of the [Lichess open puzzle database](https://database.lichess.org/#puzzles), verified 4,096 training puzzles rated 2000+ (median 2259), and reserved 2,048 other expert puzzles for a fresh check. Puzzle IDs and solution paths were screened against the public test, development boards and a verified index covering 27,747,965 earlier position families. Training and fresh lines came from different games and shared no path families. This does not exclude every possible related game. The original public benchmark comes from [ChessBench](https://storage.googleapis.com/searchless_chess/data/puzzles.csv).

Each fit saw 16,384 positions in 128 updates. Six initial recipes and four exploratory follow-ups used three paired head initializations and shuffles each, all on one frozen trunk. Each 25% recipe used 12,288 ordinary replay boards and one choice from each of the 4,096 puzzles. First and later targets came from the same lines. Later choices were sampled uniformly within a puzzle after the first turn. 61% were final choices. Puzzle ratings describe the starting problem and may overstate the difficulty of a later choice.

| Training mix | All / 10,000 | Hard / 3,778 | 2000+ / 1,855 | Fresh 2000+ / 2,048 | Ordinary hits / 32,768 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Echo | 6,290 | 1,342 | 410 | 468 | 16,423 |
| Ordinary replay | 6,289.3 | 1,339.7 | 408.7 | 467.7 | 16,423.7 |
| 25% first moves | 6,619.3 | 1,402 | 410.3 | 475.7 | 16,285.3 |
| 25% later moves | 6,363.7 | 1,346.3 | 405 | 469.3 | 16,397.3 |
| 25% split equally | 6,486.3 | 1,370 | 404.7 | 474.3 | 16,350.7 |
| 25% first moves with softer targets | 6,391 | 1,359.3 | 409.7 | 478.7 | 16,400 |
| 12.5% first moves plus Pawn guidance | 6,509.7 | 1,377 | 410 | 477.7 | 16,371.7 |

Fractional counts are means over three fitted heads. Ordinary hits count agreement with a best-scored legal move on development boards. Playing strength in games remains untested for these rerankers. Softer targets blended 75% of Echo's original probabilities with 25% target probabilities. The Pawn-guided run blended 75% released Pawn probabilities with 25% original labels on ordinary boards only.

The first-move curriculum gained 171 hard lines and lost 111 on average. At 2000+ it gained 58 and lost 57.7. Compared with unchanged Echo, the average difference of +60 hard solves had a paired 95% interval of +31 to +90. On the fresh expert set, +7.7 had an interval of −14 to +29. Ordinary agreement fell 0.42 percentage points. The gentler version cost 0.07 points and gained 17 hard lines. The intervals resample whole evaluation items with fitted heads kept together. They omit variation across backbone seeds and multiple-comparison adjustments.

**Next test.** Keep the unchanged player as a control. On training-only boards, use a larger teacher to compare plausible continuations and train the small policy to rank the winner higher against its own strongest alternatives. Compare four and eight proposals, then test rescoring the entire legal list. Mix ordinary replay with expert first moves and protect correct choices with a penalty for drifting from the original policy. Compare repeated backbone seeds and color-swapped games at matched budgets before promoting any model. The coupled attention maps did not beat an independent-map control on the mixed curriculum. The data result is stronger than the case for this new architecture.

[Benchmark results](../../benchmarks/results/v17-errors.json)

[Back to results](../README.md#results)
