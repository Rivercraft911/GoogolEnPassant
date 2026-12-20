# How good is the move Book is trying to learn?

On the 8,192 familiar development boards, choosing the most likely move under the **80/20 training target** gained 1.60 expected points per 100 decisions over L1-long. Book trailed L1-long by 0.93 at 10M, 0.60 at 30M and 0.41 at 60M. The training target can favor a better move than the teacher. The student still has to recognize when to make it.

[Method](../training/v64-quality.md) · [Grades](../../benchmarks/results/v64-quality.json) · [Games and loss](v64-laws.md)

## Paired move quality

Book has 982,214 weights and uses one forward call with two traversals. All six students share seed 6411. We compared the greedy choices of the students, L1-long, the highest scored archive move and the exact blended policy. The last two require archive information at decision time. They are references for supervision. Stockfish 19 graded the 15,785 distinct choices offline from the original mover's perspective, with a fresh game for each search. A draw earns half.

| Compared with L1-long | Different moves | Better | Worse | Change at 16,384 nodes, 95% interval | At 4,096 nodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Book 2M | 2,659 | 546 | 1,209 | −1.75 (−2.02 to −1.49) | −1.70 |
| Book 4M | 2,328 | 521 | 1,013 | −1.41 (−1.66 to −1.17) | −1.43 |
| Book 8M | 2,051 | 474 | 844 | −1.02 (−1.25 to −0.80) | −1.02 |
| Book 10M | 1,978 | 455 | 823 | −0.93 (−1.15 to −0.70) | −0.91 |
| Book 30M | 1,686 | 426 | 655 | −0.60 (−0.80 to −0.40) | −0.58 |
| Book 60M | 1,558 | 411 | 589 | −0.41 (−0.60 to −0.23) | −0.43 |
| 80% L1-long, 20% archive | 1,663 | 876 | 220 | +1.60 (+1.42 to +1.79) | +1.38 |
| Archive | 3,779 | 1,722 | 670 | +2.65 (+2.42 to +2.90) | +2.09 |

Changes are expected points per 100 decisions, averaging over every board including ties. Different moves can receive the same score. The intervals resample paired boards. At the larger node budget the successive changes in Book were +0.35 (+0.15 to +0.55), +0.39 (+0.22 to +0.56), +0.09 (−0.05 to +0.24) and +0.33 (+0.16 to +0.51). The 30M player changed its choice on 1,197 boards relative to 10M. Only 238 required new analysis because the other moves already had verified grades.

On the 1,476 positions with up to 12 pieces, the 10M student was 0.50 points behind L1-long and the exact blend was 0.76 ahead. On the other 6,716 positions, Book was 1.02 behind and the blend was 1.78 ahead.

The final doubling changed 868 decisions. Of these, 157 required fresh analysis. The gain was +0.18 points (+0.03 to +0.33) over 30M. On the smaller-material subset it was +0.09 points (−0.14 to +0.33). From 10M to 60M the gains were +0.51 overall (+0.32 to +0.71) and +0.37 with up to 12 pieces (+0.03 to +0.73).

An accurate reference can still be hard to learn from. In the [matched 10M comparison](v64-recovery.md), training Book on the blend gained 7.28 percentage points on complete puzzles over training it on the archive alone. The archive often scores only one or two moves. L1-long gives the student information about alternatives on every board.

## Where did the improvement come from?

The [agreement analysis](../../benchmarks/results/v64-agreement.json) splits the boards by whether L1-long and the 80/20 target chose the same move. We made this split after examining the early results. The comparisons from 10M to the longer schedules were specified in advance.

| Favorite of L1-long and the target | Boards | 2M vs L1-long | 10M vs L1-long | 10M minus 2M, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Same | 6,529 | −2.47 | −1.46 | +1.01 (+0.78 to +1.25) |
| Different | 1,663 | +1.06 | +1.17 | +0.10 (−0.50 to +0.71) |

After weighting by group size, 0.807 of the 0.828 points gained came from positions where L1-long and the target already agreed. On those boards Book made fewer costly errors. On the 1,663 disagreements, 10M Book picked L1-long's move 900 times, the blend's move 328 times and another move 435 times. The 2M player had picked the blend's move 336 times. These groups can differ in difficulty. A stronger overall fit can leave the specific advantage of the blend largely unused.

At 30M the gain over 10M was +0.36 (+0.17 to +0.55) on the 6,529 agreements and +0.23 (−0.20 to +0.68) on the disagreements. On disagreements the student picked L1-long's move **969** times, the blend's **304** times and another move **390** times. The overall gap to L1-long narrowed because fewer choices scored worse. The number that scored better also fell. The [policy emphasis comparison](../training/v64-focus.md) tests whether extra weight on disagreements can change this pattern.

At 60M, the gain over 10M was +0.48 (+0.26 to +0.69) on agreements and **+0.66 (+0.15 to +1.15) on disagreements**. On disagreements, the student picked L1-long’s move 1,003 times, the blend’s 315 times and another move 345 times. The student improved even though it chose the blend’s favorite 13 fewer times than at 10M. On this subset the average cost of worse moves fell from 1.53 to 0.86 points per 100 while gains from better moves changed from 2.70 to 2.68. Avoiding expensive mistakes accounts for the improvement.

## When the archive suggests a correction

The [probability analysis](v64-probability.md) follows both favored moves, including cases where neither ranks first for the student.

At 4,096 nodes, 626 archive favorites led L1-long by at least 0.10 expected points. The 80/20 target changed the favorite on 343 of those boards and kept it on 283. At the larger budget, 270 and 206 of those preferences still cleared 0.10. We kept every original flag in the following comparison, including reversals.

| 4,096-node selection | Cases | 2M chose L1 | 10M chose L1 | 10M chose archive | 10M chose another move |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archive ahead, blend kept L1 | 283 | 185 | 218 | 21 | 44 |
| Archive ahead, blend changed | 343 | 155 | 184 | 74 | 85 |
| L1 ahead, blend kept L1 | 121 | 82 | 98 | 4 | 19 |
| L1 ahead, blend changed | 59 | 29 | 36 | 10 | 13 |

On the 343 flagged positions where the blend changed its favorite, the target gained 30.95 points per 100 at 16,384 nodes. The 10M student gained 8.67. The reverse choice matters too. Where L1-long led by the same threshold, only 57 of 180 cases still met it at the second budget. Shallow labels contain substantial disagreement with the deeper judge.

At 30M the student picked the archive favorite on 60 of the 343 flagged disagreements, down from 74. It picked L1-long's move on 197, up from 184. Its deeper grade relative to L1-long was +7.66 points per 100 on these boards.

At 60M, the student picked the archive favorite 67 times and L1-long’s move 200 times. Its deeper grade relative to L1-long was +9.08 points per 100. On the other 283 boards where the blend kept L1-long’s move despite the shallow advantage for the archive, the 60M player picked L1-long 247 times and the archive only ten times.

Stockfish contributed to the archive, so the judge shares some of its biases. No prior move history was available. Neither a positive target gap nor a lower loss establishes that a trained student will beat L1-long in games.
