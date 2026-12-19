# How many passes should Echo use?

**Use two passes with the 10M checkpoints.** Both sizes solved more puzzles and converted more winning endings at the depth they learned. Doubling the number of block applications from eight to sixteen cost Book 20.57 percentage points of conversion and Blunder 22.66.

[Protocol](../training/rev2-passes.md) · [Fixed models and openings](../../benchmarks/results/v63-passes-plan.json) · [Development panels](../../benchmarks/results/v63-passes-panels.json)

Each of the three fits per size saw 10M positions with the 80% L1-long and 20% archive policy. Book has 982,214 parameters and Blunder has 469,142. A pass means one traversal of the same four board blocks. We changed only the number of traversals at inference. Even at four passes the player receives a single board and picks a legal move in one network call without search.

## Games against the usual two passes

The [11,520 games](../../benchmarks/results/v63-passes-games.json) finished within the limit. Each row gives the altered player's results over 320 opening families, both colors and three runs at that size. Draws count half. For each 95% interval we sampled the opening families with replacement 20,000 times, keeping all colors and seeds together.

| Player | Passes | Wins | Draws | Losses | Score | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Book | 1 | 18 | 478 | 1,424 | 13.39% | 12.37–14.43% |
| Book | 3 | 336 | 1,042 | 542 | 44.64% | 43.15–46.15% |
| Book | 4 | 167 | 924 | 829 | 32.76% | 31.30–34.24% |
| Blunder | 1 | 16 | 375 | 1,529 | 10.60% | 9.69–11.54% |
| Blunder | 3 | 286 | 982 | 652 | 40.47% | 39.09–41.88% |
| Blunder | 4 | 119 | 797 | 1,004 | 26.95% | 25.65–28.26% |

The second pass contributes substantially. The main test of adding a third pass put both players below 50%, including the upper ends of both intervals. The move head learned to read the state after two traversals. Either reading it early or continuing to transform the board can change its meaning. These matches cannot establish how much computation a separately trained player could use.

## Puzzles and endgames

Each row averages three fitted models. All settings use the same 8,192 ordinary boards, 10,000 public puzzle lines, 256 winning endings and 256 drawn endings. Move agreement uses the best recorded archive moves, counting ties. Win conversion requires finishing the game. These are development cases. The [independent 10M test](rev2-confirmation.md) used different cases.

| Player | Passes | Move agreement | Complete puzzles | Wins converted | Draws held |
| --- | ---: | ---: | ---: | ---: | ---: |
| Book | 1 | 42.46% | 53.78% | 48.18% | 100% |
| Book | **2** | **53.38%** | **73.40%** | **79.95%** | 100% |
| Book | 3 | 51.81% | 71.38% | 68.49% | 100% |
| Book | 4 | 49.02% | 67.30% | 59.38% | 100% |
| Blunder | 1 | 38.81% | 47.82% | 46.48% | 99.87% |
| Blunder | **2** | **51.52%** | **69.25%** | **72.66%** | 100% |
| Blunder | 3 | 48.99% | 64.57% | 66.02% | 100% |
| Blunder | 4 | 44.67% | 57.36% | 50.00% | 100% |

From two passes to three, Book converted 526 wins across all fits instead of 614. The change was −11.46 percentage points (95% paired interval −15.49 to −7.42). Blunder went from 558 wins to 507, a change of −6.64 points (−10.55 to −2.86). Intervals resample starting positions with all three seeds together.

## Could a player learn when to stop?

The third pass sometimes solved a line that two passes missed. It lost more solutions than it gained in every fit. These counts cover 30,000 attempts at the same 10,000 cases per size.

| Change at three passes | Book | Blunder |
| --- | ---: | ---: |
| Newly solved lines | 962 | 1,100 |
| Previously solved lines lost | 1,567 | 2,503 |
| Net change | −605 | −1,403 |
| Change in solution rate | −2.02 pp | −4.68 pp |
| 95% interval on change | −2.38 to −1.65 | −5.11 to −4.24 |

Even perfect hindsight about which fixed depth to use for each complete line could add only 3.21 points to Book and 3.67 to Blunder when choosing between two and three passes. Choosing per move or retraining the network would be different tests. A practical rule would have to recognize the useful cases before the answer was known, then beat the two-pass player in fresh games at a stated cost per move.

### Spend the extra pass on close calls

We [specified two rules](../training/rev2-passes.md#what-if-two-moves-look-equally-good) after the fixed-depth comparison. The first keeps the two-pass move unless its probability is less than twice that of the second choice. On those turns, use the third pass. The second rule always averages the scores before softmax at passes two and three. Both read the same sequence of hidden states from each frozen 10M model.

| Player and rule | Solutions gained | Lost | Solved | Change, pp (95% interval) | Ordinary move agreement, change in pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Book, close calls | 901 | 1,277 | 72.14% | −1.25 (−1.59 to −0.92) | −1.15 |
| Book, mean scores | 571 | 697 | 72.98% | −0.42 (−0.67 to −0.18) | −0.29 |
| Blunder, close calls | 994 | 1,773 | 66.65% | −2.60 (−2.97 to −2.22) | −1.59 |
| Blunder, mean scores | 697 | 1,093 | 67.93% | −1.32 (−1.61 to −1.03) | −0.50 |

The close-call rule chose the deeper output on 20.23% of Book's puzzle moves and 23.08% of Blunder's. On ordinary boards, the rates were 52.40% and 53.43%. We computed both outputs throughout to evaluate the rules. These fractions describe which move was used. Timing a conditional implementation would need a separate test.

The [paired results](../../benchmarks/results/v63-passes-uncertain.json) reproduce the fixed-depth averages at both sizes. Neither rule improved complete solutions at either size. Both also reduced ordinary agreement. We stopped here under the stated rule for advancing to games. These tests leave open whether training specifically for a range of depths could help.

## What if the third pass is part of training?

We trained a separate three-pass model at each size and compared it to its two-pass control. Both started from identical weights, saw the same 1M positions in the same order and completed the full 1,954-update schedule on Metal. The [predefined test](../training/rev2-passes.md#does-training-with-a-third-pass-change-the-answer) used one seed, 6231. The four shared blocks and parameter counts stayed fixed.

| Three passes vs two | W / D / L | Score (95% interval) | Puzzle change, pp | Win conversion change, pp |
| --- | ---: | ---: | ---: | ---: |
| Book | 171 / 333 / 136 | 52.73% (50.23–55.23) | +1.15 (+0.47 to +1.84) | +4.69 (−1.56 to +10.94) |
| Blunder | 170 / 319 / 151 | 51.48% (48.75–54.14) | +0.20 (−0.49 to +0.89) | −1.17 (−7.42 to +4.69) |

The [1,280 games and panels](../../benchmarks/results/v63-third.json) include both colors on the same 320 opening families. Each fit attempted 10,000 puzzle lines, 256 wins and 256 draws. All four held every draw. Book solved 6,127 lines with three passes and 6,012 with two. Its score interval excludes 50% by a small margin for this seed. Neither size reached 55%. The intervals capture variation over openings or cases, with no adjustment for the other experiments.

Book spent 401 seconds on updates with two passes and 899 with three. Blunder took 275 and 613 seconds. The runs shared the Mac with different workloads, so the times cannot isolate the cost of a pass. A third pass trained from scratch remains worth revisiting if extra computation is cheap. For a fixed inference budget the stronger evidence still supports two passes.

## What does each pass cost at play time?

The [CPU timings](../../benchmarks/results/v63-passes-timing.json) cover 41,472 decisions by the frozen 10M models. We timed one move at a time on the M4 Pro, including board encoding, inference, legal move selection and synchronization. Each comparison uses the same weights, 384 boards, three seeds and three repeats. We warmed up both players, alternated which went first and rotated the order of depth tests. There was no simultaneous training or match job.

| Player | Passes | Median, ms | 95th percentile, ms | Matched two-pass median, ms | Time change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Book | 1 | 1.517 | 1.671 | 2.658 | −42.9% |
| Book | 3 | 3.833 | 4.098 | 2.689 | +42.5% |
| Book | 4 | 4.989 | 5.287 | 2.699 | +84.8% |
| Blunder | 1 | 1.287 | 1.398 | 2.220 | −42.0% |
| Blunder | 3 | 3.168 | 3.345 | 2.237 | +41.6% |
| Blunder | 4 | 4.117 | 4.345 | 2.246 | +83.3% |

On this machine, increasing Book from two to three passes added 1.14 ms per move. The result applies to single-board play. Batched game generation and GPU training have different costs.
