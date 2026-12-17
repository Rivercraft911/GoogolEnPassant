# Blunder at 61 million positions

**Blunder solved 6,879 of 10,000 puzzles and scored 48.83% in 128 games against released Pawn.** That match was close enough that we cannot tell which player is stronger. Released Pawn still solved 585 more puzzles. Blunder has 469,142 parameters, just under half of Pawn's 942,057.

The [Echo design](../training/model-family.md) trained at 4,702 positions per second on one M4 Pro, with 3 hours 36 minutes of optimizer updates. Between [10M](blunder-10m.md) and 61M, move loss fell from 1.742 to 1.629 on the same 8,192 development boards. Blunder solved 1,245 new public puzzles and lost 459 previously solved ones, a net gain of 786.

## How often was the solution among the top moves?

We ranked the moves available to each player on the prescribed solution boards. The first score below counts complete lines the player solved. The next three columns show how many lines **a perfect selector could solve** if it could pick from that many moves on every turn. Those are upper bounds for the existing rankings.

| Player | Training positions | Solved at 1600+ | Best of 2 | Best of 4 | Best of 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blunder | 10M | 1,206 | 2,368 | 3,187 | 3,602 |
| Blunder | 61M | 1,584 | 2,651 | 3,383 | 3,675 |
| Earlier local Pawn | 10M | 1,279 | 2,400 | 3,218 | 3,608 |
| Released Pawn | ~180M | 1,812 | 2,847 | 3,483 | 3,708 |

On 3,778 hard puzzles, Blunder's two best moves covered 283 more lines after the longer run. The paired 95% interval was 232 to 335. The 61M player solved 41.93% outright. Perfect choices from two moves would reach 70.17%. To cover 95% with these rankings would take at least seven moves on hard puzzles and eight on the 1,855 expert puzzles rated 2000 or higher.

There were 894 hard puzzles where the player made just one mistake and ranked an accepted move second. That happened on the first decision 498 times and later 396 times.

**Next test.** Give the teacher eight continuations per training board. Compare eight moves with one reply each against two moves with four replies each. [V49](../datasets/quality.md#v49-can-echo-keep-the-win-after-a-good-start) showed that different replies can expose different mistakes. Keep the public answers out of training and test whether the student improves both first and later choices at the same size.

## Did the gains carry into games?

Each rival had its own set of 64 openings. Both checkpoints played each opening in both colors. The table shows Blunder's score with draws worth half a point.

| Opponent | Score at 10M | Score at 61M | 61M wins / draws / losses | 95% interval at 61M |
| --- | ---: | ---: | ---: | ---: |
| Earlier 10M Echo | 45.31% | 59.38% | 52 / 48 / 28 | 53.91% to 64.84% |
| Earlier 10M local Pawn | 47.66% | 58.20% | 41 / 67 / 20 | 53.13% to 63.28% |
| Released Pawn | 31.25% | 48.83% | 35 / 55 / 38 | 42.58% to 55.08% |

Across all three opponents, the improvement averaged 14.06 percentage points, with a paired 95% interval of 9.24 to 18.75. We replayed all 768 games. The starts used eight random legal half-moves. This test gives no Elo estimate.

## Limits

One Blunder seed, 2701, played both checkpoints. The 95% intervals resample whole puzzles or opening pairs 20,000 times. They omit retraining and selection uncertainty. Training budgets differ. Blunder beat the earlier local Pawn by 706 puzzles, or 707 after excluding the 281 possible overlaps identified in [V48](blunder-10m.md).

We checked all 23,251 decisions per checkpoint against the archived choices. Equivalent final mates count. Both players promote only to a queen, so two puzzles requiring knight promotions stay out of reach. This public panel has guided previous experiments.

[Rankings and paired results](../../benchmarks/results/v50-rankings.json) · [All results](../README.md#results)
