# Adding a third pass for the final quarter of 60M

**The third pass helped on puzzles. Its effect on games remains
uncertain.** At 60M, Book solved 83 more full lines and gained 1.48
percentage points against L1-long. It scored 50.55% against ordinary
Book in 640 games. Keep two passes as the baseline for the next
comparison. The late model is the more accurate puzzle player.

[Study plan](../training/v64-late.md) · [All scores and paired intervals](../../benchmarks/results/v64-late.json) ·
[Original 10M comparison](v64-depth.md)

## Does the 10M result carry over?

Both players use 982,214 weights. Standard Book applies four shared
blocks twice. The alternative trains the same way for three quarters
of the schedule, then repeats the blocks three times in the final
quarter and during play. Both take the highest-scoring legal move in
one forward call. Neither searches.

| Training positions | Passes | vs L1-long | vs Pawn | vs standard Book |
| --- | --- | ---: | ---: | ---: |
| 10M | Two | 30.86% | 47.27% | — |
| 10M | Two then three | 35.39% | 49.45% | 50.78% |
| 60M | Two | 38.98% | 58.13% | — |
| 60M | Two then three | 40.47% | 59.69% | 50.55% |

Each cell uses both colors on 320 opening families. The first question
was whether the gain against L1-long persisted. Changes below are
percentage points. The last column subtracts the 10M effect from the
60M effect within each family. For the direct match the table gives
the score above or below 50%.

| Effect of switching | At 10M | At 60M | Change in effect |
| --- | ---: | ---: | ---: |
| vs L1-long | +4.53 [+1.33, +7.73] | +1.48 [−1.72, +4.77] | −3.05 [−7.66, +1.56] |
| vs Pawn | +2.19 [−1.02, +5.39] | +1.56 [−1.80, +5.00] | −0.63 [−5.39, +4.22] |
| vs standard | +0.78 [−1.72, +3.20] | +0.55 [−2.11, +3.20] | −0.23 [−3.91, +3.52] |

The 60M result is smaller than the original gain against L1-long.
The paired intervals still allow both a modest benefit and no gain.
Comparing the two changes directly leaves open whether adding the
pass helps less as the training set grows. In direct play the 60M late model
won 148, drew 351 and lost 141. This gives 148 + 351/2 = 323.5 points,
just 3.5 above an even split. The 95% interval of 47.89–53.20%
includes 50%, so these games leave the direction of the effect open.

The [55% target](../training/v64-local.md#decision) is the minimum
head-to-head score we chose for replacing standard Book. Here that
means 352 points from 640 games. A smaller advantage can be real.
The threshold sets how large a gain we want before switching recipes.
Independent confirmation and the puzzle and endgame checks still
apply. We measure performance against Pawn and L1-long separately.

## Original 96 starts

| 60M player | vs L1-long | vs Pawn | vs standard |
| --- | ---: | ---: | ---: |
| Two | 38.80% | 59.90% | — |
| Two then three | 39.32% | 60.42% | 50.52% [45.97, 55.06] |

The same players faced one another on 50 other families, with two
colors on every start. Late Book won 47, drew 100 and lost 45. Its
lead over standard Book was +0.52 percentage points against each
rival, with intervals of −4.00 to +5.67 against L1-long and −6.06
to +6.36 against Pawn. All games on both sets finished.

## Policy, tactics and endgames

| 60M player | Policy KL ↓ | Lines / 10,000 | Wins / 256 | Draws / 256 |
| --- | ---: | ---: | ---: | ---: |
| Two | 0.13322 | 7,627 | 233 | 256 |
| Two then three | 0.12393 | 7,710 | 231 | 256 |

KL against the blended move targets on 8,192 boards dropped 6.98%
(−0.00930 nats, 95% interval −0.01024 to −0.00836). The change in
puzzle success was +0.83 points [+0.42, +1.23]. Two fewer won endings
converted, a change of −0.78 points [−4.30, +2.73]. This leaves the
[ending checks](../training/v64-local.md#decision) unresolved.

**On the 1,915 lines L1-long missed, late Book solved 285 and
standard Book solved 261.** The late model retained 202 solutions,
gained 83 and lost 59. Its net gain of 24 is +1.25 points
[+0.05, +2.45]. It gained a net 59 on the lines L1-long solved.
On the 1,561 lines both L1-long and Pawn missed, a subset of the
first group, the net gain was 19 solutions, or +1.22 points [+0.06, +2.37].
These are small secondary effects on public puzzles, with no
adjustment for multiple comparisons. They warrant an independent
check. They do not establish better play against the teacher.

## Cost and checks

The new run resumed the ordinary 60M checkpoint at 45M. The weights,
optimizer states and random key matched at step 87,930. We verified
the order of all 120 blocks and their row permutations. After the split, the main
run initialized a separate evaluation model after each million
positions. This advanced its random key. The model
uses no dropout. Shuffles depend on the seed and block index.
Both runs ended at step 117,240 and used the same cached labels.

| Schedule | First 45M | Final 15M | All updates | Block applications per move |
| --- | ---: | ---: | ---: | ---: |
| Two | 320.3 min | 99.1 min | 419.4 min | 8 |
| Two then three | Shared | 129.6 min | 449.9 min | 12 |

The late pass adds 12.5% to total training block applications. Recorded
student time rose 7.28%. Power conditions differed on the M4 Pro.
Comparing just the final 10M at normal speed, the new updates took
about 45% longer. The extra work for this experiment was 129.6 minutes
of updates and 2,496 new games. All 4,864 reused games were checked.

Draws count half. The 95% intervals resample four-ply families for
games and paired cases for the panels. These are familiar development
positions and one seed, 6411. We selected the 10M result for follow-up
because of its favorable score. That selection can overstate the size
of the original effect.
