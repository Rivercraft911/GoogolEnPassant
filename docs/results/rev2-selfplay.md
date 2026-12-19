# How much can we learn from finishing our own games?

**The same move won the comparison again 41.8% of the time.** Splitting the [Blunder disagreement study](rev2-question.md) into two groups made the other move win 30.7% of repeat tests. The rest were ties. Training on a single noisy verdict risks reinforcing a move rewarded by a later mistake.

The original experiment started with 8,192 positions. The 469,142-parameter Blunder had trained for 10M visits and proposed a different move from L1-long. Both proposed moves were played out against each of two frozen opponents, V1 Book and V1 Blunder. The 10M player made the remaining decisions on its own side. At inference the player still chooses from the original board in one network call. The training experiment ultimately scored **49.09% against its parent** (95% interval 47.53–50.75%). It trained on selected pairs, a different procedure from reinforcement learning on every turn.

## What happens when we repeat the experiment on the same board?

Each repeat provides four continuations, one for each combination of proposal and opponent. On each board, use two repeats to choose the better scoring proposal. Check that decision using the remaining two repeats against the same pair of opponents. Repeat for every way to form two groups. Exclude ties in the first group from the last three columns.

| Pieces at the original decision | Boards | First group picked a winner | Same winner | Opposite winner | Tie on retest |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 7,034 | 63.19% | 41.81% | 30.67% | 27.52% |
| 2–12 | 3,517 | 54.34% | 40.32% | 24.98% | 34.70% |
| 13+ | 3,517 | 72.05% | 42.93% | 34.97% | 22.11% |

There were 26,670 decisions with a winner in the first group over all six splits. The other half agreed on 11,150, reversed 8,180 and tied 7,340. The 95% intervals are 40.68–42.95%, 29.68–31.67% and 26.76–28.32%. Splits share games. Each resample kept all six splits together and resampled original games within material groups. These are retrospective estimates for the players and cases studied. We have no ground truth for the best move here.

## What would more repeats buy?

For one repeat, measure the difference between the two moves' final scores, averaged over the opponents. Estimate its random variation within each board, then average these variances across boards to get `W`. Calculate the variance between boards of the observed four-repeat means. Under independent sampling across repeats, subtract `W/4` from this variance to estimate how much expected margins vary across positions, `B`. With `k` repeats, the estimated share of variance due to differences in expected margins is `B / (B + W/k)`.

| Positions | Four repeats (95% interval) | Eight, projected | Sixteen, projected |
| --- | ---: | ---: | ---: |
| All | 26.56% (22.80–30.04) | 41.98% | 59.13% |
| 2–12 pieces | 45.28% (40.55–49.46) | 62.34% | 76.80% |
| 13+ pieces | 17.33% (11.93–22.18) | 29.54% | 45.61% |

This share describes variation in score differences. It cannot tell us how many moves are correct, whether the players are near optimal or how much stronger a student would become. Extra repeats reduce sampling noise while leaving opponent bias and the two-move restriction intact. The projections hold the set of boards, players and continuation rules fixed. At a fixed total cost, more repeats leave fewer boards to learn from.

## Work per training example

The [receipts](../../benchmarks/results/v63-repeatability.json) cover 125,192 verified continuations and 5,284,962 half-moves. These counts include usable finishes from positions later omitted for incomplete coverage or material balance. Each of the 7,034 retained training pairs cost about 751 half-moves on average. The first move of each continuation was forced.

The local files for selection and packed results finished about 3 hours 19 minutes apart. That gives about 443 verified half-moves per elapsed second including local waits, replay and packing. These are approximate file times for this workload. Full games, a different network or different hardware need a new measurement. We cannot use the measured B200 rate for training on prepared boards to price generating games.

[Analysis code](../../benchmarks/reporting/rev2_repeatability.py) · [Reproduction and next check](../training/rev2-selfplay.md)

## Does the value head help?

**Blunder's prediction before the move reduced squared error on the final score by 47.94% compared with predicting a draw every time.** This uses the value output from the same 10M checkpoint. The second check asks what the prediction would change during training. Subtracting a pre-move prediction from the final score gives a move more credit when the result beats expectations. For instance, a draw from a losing position can earn positive credit.

| Half-moves after the starting decision | Eligible turns | Squared error using 0.5 | Using the value head | Reduction in squared gradient, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| 2 | 25,180 | 0.19057 | 0.09585 | 49.70% (48.10–51.24) |
| 10 | 19,930 | 0.18552 | 0.10026 | 45.43% (43.65–47.18) |
| 30 | 13,078 | 0.17877 | 0.09390 | 47.06% (44.82–49.21) |
| All | 58,188 | 0.18619 | 0.09692 | 47.68% (46.31–49.03) |

The last column compares the squared length of the policy gradient at the move logits, averaged across eligible turns. It fell from 0.10051 to 0.05259. A smaller second moment suggests a useful training baseline. We made no parameter updates. The diagnostic cannot tell us how much game strength would change or how many games the student could save.

We used the [fixed offsets and draw seed](../training/rev2-selfplay.md#check-a-baseline-without-updating-the-player) across both rivals and both proposals. Of 84,408 possible turns, 23,845 fell after the game ended and 2,375 had a forced move. At least one turn remained for 6,676 of the 7,034 source games. The CPU policy reproduced every sampled choice. Intervals resample whole source games within material groups. Earlier filtering and the use of only two fixed opponents limit transfer to fresh games.

[Measured errors and intervals](../../benchmarks/results/v63-advantage.json) · [Code](../../benchmarks/reporting/rev2_advantage.py) · [Proposed pilot](../training/rev2-selfplay.md#proposed-first-learning-experiment)
