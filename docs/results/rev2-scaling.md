# Are the next five million boards worth more than replay?

**Blunder scored 50.39% against its replay twin in 1,920 games.** The 95% interval of 48.85–51.95% leaves the match undecided. Fresh examples helped on familiar puzzles. They earned 50 additional complete solutions per 10,000 cases on average. The endgame estimate also favored fresh training, with substantial uncertainty.

[Training and evaluation procedure](../training/rev2-scaling.md#a-local-test-of-the-value-of-fresh-examples) · [Results for all 4,224 games and checks](../../benchmarks/results/v63-revisit.json)

## What we held fixed

Each comparison used a 469,142-weight Blunder. At 5M visits we saved its weights, optimizer moments and counters. One copy saw the next 5M boards. The other saw the same first 5M again with fresh permutations. Each took exactly 19,540 updates over 10M visits on the Mac with the same schedule, 80% L1-long move probabilities, 20% archive probabilities and the archive value target. We repeated this with seeds 6211, 6212 and 6213. All players used two passes through four shared blocks and one network call per move.

## Playing freely

| Fresh Blunder against replay | Wins | Draws | Losses | Score |
| --- | ---: | ---: | ---: | ---: |
| All three seeds | 461 | 1,013 | 446 | 50.39% |

The separate seed scores were 49.84%, 50.55% and 50.78%. Every pair played both colors on the same 320 opening families. We gave draws half credit. No game reached the cap.

| Common opponent | Fresh score | Replay score | Difference in points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Pawn | 40.10% | 40.89% | −0.78 | −4.78 to +2.98 |
| L1-long | 25.35% | 23.18% | +2.17 | −1.16 to +5.40 |

Each score against a common opponent used 576 games from 96 starts in 50 families. The intervals resample whole four-ply families with both colors and all three seeds together. These are development openings. The [independent 10M matches](rev2-confirmation.md) used separate starts.

## Comparing decisions

| Check | Cases per fit | Fresh | Replay | Fresh minus replay, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Archive policy loss | 8,192 | 1.60853 | 1.61128 | −0.00275 (−0.00546 to −0.00002) |
| Top archive move | 8,192 | 51.52% | 51.46% | +0.06 pp (−0.27 to +0.39) |
| Complete puzzles | 10,000 | 69.25% | 68.75% | +0.50 pp (+0.19 to +0.81) |
| Wins converted | 256 | 72.66% | 69.79% | +2.86 pp (−0.52 to +6.38) |
| Draws held | 256 | 100% | 100% | 0 pp (0 to 0) |

The paired intervals resample cases, keeping all three fits together. We used public puzzle lines and tablebase replies in the endings. The two schedules also came close on a [separate sample of 8,192 unseen positions](rev2-size.md#do-the-extra-visits-need-to-be-fresh). Recent training examples were easier for the player that saw them most recently.

**For the next pretraining run, favor new examples when they are available.** Fresh data won a small puzzle advantage and gave the higher endgame estimate. Replay remains a credible way to add updates when labeling or transfer is expensive. A second visit at 10M cannot establish the value of a third visit, the result for Book or the best schedule at 180M.
