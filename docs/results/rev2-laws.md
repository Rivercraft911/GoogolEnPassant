# How far could supervised training take Book?

**A useful next measurement is a finished 60M Book.** At that budget our middle loss scenario gives 39.3% against L1-long. Extending the early improvement in game scores gives 50.6%. A single 10M result cannot tell us which trend will hold. We have two finished training budgets for Book and three for Blunder.

[Reproduce the study](../training/rev2-laws.md) · [Measured loss](../../benchmarks/results/v63-endpoint-v59.json) · [Games](../../benchmarks/results/v63-endpoint-games.json) · [Scenarios](../../benchmarks/results/v63-laws.json)

## What we measured

We evaluated 19 existing players over 7,296 development games. All used two passes through four shared blocks and one forward call per move without search. Book has 982,214 weights and Blunder 469,142. Both trained on 80% L1-long and 20% archive move probabilities, with archive values. Each fit completed its own learning-rate decay.

| Player | Fresh positions | Fits | Policy error ↓ | vs Pawn | vs L1-long | Games per opponent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Book | 1M | 1 | 0.3361 | 30.47% | 15.36% | 192 |
| Book | 10M | 5 | 0.1761 | 49.69% | 32.45% | 960 |
| Blunder | 1M | 3 | 0.3933 | 22.57% | 11.98% | 576 |
| Blunder | 5M | 5 | 0.2641 | 38.39% | 20.42% | 960 |
| Blunder | 10M | 5 | 0.2321 | 40.36% | 25.16% | 960 |

Policy error is the average KL divergence in nats from the blended target to the player on 8,192 development boards. Adding the target entropy of 1.39153 gives cross-entropy. Even a perfect match to the mixture leaves the question of move quality open.

Each player took both colors from 96 starts in 50 opening families. Draws scored half. No games hit the cap. Book gained 17.08 points against L1-long from 1M to 10M, with a paired 95% interval of +12.11 to +22.22 over families. Its 10M score was 32.45% (29.81–34.95%). These openings and the five-seed pool differ from the [independent confirmation](rev2-confirmation.md) that gave 33.14%. The 1M Book has just one seed, and its hardware also differs from the 10M runs.

### Which test can we carry forward?

The [original sample](../../benchmarks/results/v63-endpoint-loss.json) lay just beyond the 10M training set. The [placement audit](../../benchmarks/results/v63-endpoint-overlap.json) found 8,185 of its 8,192 boards in the proposed 180M selection, allowing horizontal reflection and changes of side. The separate V59 development panel cleared all 180M. We rescored the same weights there and used V59 for every projection. Book at 10M scored 0.1777 nats on the original sample and 0.1761 on V59.

| Training prefix of proposed selection | 10M | 30M | 60M | 100M | 120M | 180M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original sample rows exposed | 9 | 15 | 725 | 4,107 | 4,108 | 8,185 |
| V59 development rows exposed | 0 | 0 | 0 | 0 | 0 | 0 |

These are placement matches. Castling rights and en passant can differ. Repeated use of V59 for diagnostics makes a separate, fresh final evaluation important.

## How much does the assumed floor matter?

The fitted power laws use the finished 1M and 10M results. With zero remaining error at infinite data, doubling the data reduces Book's error by 17.7% and Blunder's by 14.7%. The middle scenario assumes half of today's 10M error persists indefinitely. We chose it to test sensitivity. The data cannot identify that fraction.

| Book scenario | Error at 180M | Score vs Pawn at 180M | Score vs L1-long at 180M | Limiting score vs L1-long |
| --- | ---: | ---: | ---: | ---: |
| Zero floor | 0.0783 | 61.9% | 46.6% | 58.4% |
| 50% of 10M error remains | 0.1121 | 57.8% | 41.5% | 45.1% |
| 75% of 10M error remains | 0.1385 | 54.5% | 37.7% | 38.6% |
| Steady gain in log odds per doubling | — | 73.3% | 62.0% | — |

All four curves agree exactly at the two measured budgets. The last extends the early trend in score independently of loss and becomes implausibly strong if continued indefinitely. These are competing hypotheses. Their spread excludes additional uncertainty from openings, random seeds, data quality and changes to the recipe. No row estimates FIDE strength.

| Book, middle scenario | 10M observed | 30M | 60M | 100M | 180M |
| --- | ---: | ---: | ---: | ---: | ---: |
| Error in nats | 0.1761 | 0.1418 | 0.1274 | 0.1193 | 0.1121 |
| vs Pawn | 49.7% | 54.0% | 55.9% | 56.9% | 57.8% |
| vs L1-long | 32.4% | 37.2% | 39.3% | 40.4% | 41.5% |

### A check using Blunder

We refit each scenario using only 1M and 5M and compared it with the finished 10M results. This is a retrospective check over one doubling. The middle scenario predicted policy error well, missed high against Pawn and missed low against L1-long. The steady-gain alternative came very close against L1-long and overshot by six points against Pawn.

| 10M Blunder | Error | vs Pawn | vs L1-long |
| --- | ---: | ---: | ---: |
| Observed | 0.2321 | 40.36% | 25.16% |
| Middle scenario | 0.2304 | 43.15% | 23.23% |
| Steady gains | — | 46.35% | 25.21% |

A free three-parameter power law fits the three Blunder means with a floor of 0.148 nats. Using one seed at each budget yields 75 combinations. Twelve have no solution with a nonnegative floor. The other 63 give floors from 0.040 to 0.218. The combinations share seeds. This sensitivity rules out a precise ceiling from the available runs.

## Can self-play exceed the supervised curve?

Yes in principle. A result from a game can reward a move the training mixture discouraged. Once we optimize for game outcomes, the error against the old labels can rise as strength improves. Our [earlier Blunder experiment](rev2-selfplay.md) scored 49.09% against its parent after learning from selected pairs. We have yet to demonstrate a gain from full-game policy updates.

The next evidence should come from [completed budgets with a shared training prefix](../training/rev2-laws.md#measure-more-budgets-in-one-run), then a [controlled self-play test](../training/rev2-selfplay.md#proposed-first-learning-experiment) against the frozen parent and other opponents. Grandmaster-level play under one million weights remains an open research goal.
