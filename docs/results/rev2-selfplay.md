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
