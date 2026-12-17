# What should a tiny player learn?

An L1-long teacher helped Echo pick better moves early in training. We still need to explain why. Three tests with frozen players and one replay of archived games leave [the family selection](../training/model-family.md) unchanged.

## V40. Do we need two designs?

At 1M training positions we had three copies each of Echo (469,142 weights) and Streams (469,162). They used three initialization seeds and one fixed order of boards. Compare all six pairs of distinct seeds within a design with all six pairs of distinct seeds across designs. The two players disagreed on **27.60%** and **27.54%** of boards, respectively. On just 31 of 8,192 boards, all three Echo players chose one move and all three Streams players another. Regrouping the six players into mixed trios produced 31, 36 and 39 such splits.

| Decision | Best archive move / 100 | Engine points / 100 |
| --- | ---: | ---: |
| One player, averaged over six | 40.763 | 47.531 |
| Three seeds of one design | 41.439 | 47.823 |
| Three seeds across designs | 41.433 | 47.795 |

Each trio used one copy per seed. The majority chose the move. A three-way tie split credit equally. The first measure uses all 8,192 ordinary development boards and allows ties for best recorded move. The second uses Stockfish 19 at 4,096 nodes per forced move on 1,024 of those boards.

The [three-seed vote](../../benchmarks/results/v40-consensus.json) gained **0.292 expected points per 100** over a single player. Its paired 95% interval ran from +0.045 to +0.550. Mixing designs changed that vote score by −0.028 points, with an interval from −0.228 to +0.177. The intervals resample boards after averaging over the six existing players.

**Next test.** On fresh training boards, compare a student that sees the distribution of three teachers’ votes with a student that sees one randomly chosen vote per board. Both get the same boards, archive fraction and updates. The vote costs additional evaluations during data preparation. Each student still makes one call during play.

## V41. Can the teacher rank moves with missing scores?

In the [V39 training set](hybrid.md), the archive scored **2.18 of 29.62 legal moves** on average. L1-long put 44.92% of its probability on moves without scores. Our 80/20 mix gave those moves 35.94% of the training target. A missing score tells us nothing definite about the move’s quality.

We checked 2,265 distinct moves proposed by the sixteen 1M players on the same 1,024 boards. On 361 boards at least two proposed moves had no archived score. We asked which of those unscored moves to choose, then read the existing Stockfish scores. Ties split credit evenly.

| Rule on the 361 boards | Expected points / 100 |
| --- | ---: |
| Choose uniformly among distinct unscored proposals | 40.30 |
| Take the most votes among those proposals | 41.56 |
| Take the highest L1-long probability among those proposals | 45.01 |

The [teacher’s ranking](../../benchmarks/results/v41-coverage.json) beat voting by **3.44 points per 100** with a paired 95% interval of +1.98 to +4.94. It improved 85 choices, lost 41 and tied 235. Across all 1,024 boards, allowing scored proposals too, the 80/20 blend beat archive ranking by 0.56 points per 100 (+0.16 to +0.95). The archive splits ties, including cases where it scored none of the proposals.

This comparison fixes the candidate list. It measures information the teacher could provide. A student must also find those moves on its own.

**A clean control.** Keep the teacher probabilities on scored moves. Randomly permute the remaining probabilities among each board’s unscored legal moves during label preparation. This keeps total probability and entropy fixed while removing the ranking signal. Compare the original mix and the shuffled mix on the same three seeds. [Zhao et al.](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhao_Decoupled_Knowledge_Distillation_CVPR_2022_paper.pdf) separated target and alternative classes in image classification. Here the split depends on which moves have engine scores.

## V42. Did the student pick better moves?

**Yes on the unrestricted development check.** We graded the [six V39 players](hybrid.md) on the next 1,024 boards in the fixed development permutation. None appeared in the V41 panel. Each player could choose any legal move. Stockfish 19 evaluated the 2,220 distinct choices at 4,096 nodes per move, including moves missing from the archive.

| Training seed | Archive points / 100 | Blend points / 100 | Change |
| --- | ---: | ---: | ---: |
| 3901 | 38.77 | 39.55 | +0.78 |
| 3902 | 38.34 | 40.88 | +2.54 |
| 3903 | 37.32 | 39.57 | +2.25 |
| Mean | 38.15 | 40.00 | **+1.86** |

The [paired interval](../../benchmarks/results/v42-transfer.json) ran from +1.09 to +2.65 expected points per 100. On the separate 361 boards from V41, we restricted the players to the same unscored proposals as the teacher. The blend changed their score by −0.32 points (−1.28 to +0.56). We have no clear evidence that these students learned the teacher’s advantage on those moves. Both comparisons average seeds before 10,000 paired board resamples. Neither measures Elo.

## V43. How far should a player look during training?

We replayed [4,096 games](../../benchmarks/results/v43-horizon.json) from 512 training positions where 10M Echo and CompactReply suggested different moves. For each choice we averaged two continuations against one rival, then graded the decision using the completed games against the other rival. We swapped rivals and averaged within positions. Ties split credit evenly.

| Evidence for choosing a move | Points / 100 above a coin flip | Model evaluations per decision |
| --- | ---: | ---: |
| One move and the reply | +1.67 | 7.96 |
| Four moves per side | +1.76 | 31.34 |
| Final game result | +0.57 | 213.11 |

The deeper forecast reversed 388 of 1,024 choices. It cost 3.94 times as many calls and gained just 0.085 points per 100, with a paired 95% interval from −1.22 to +1.39. Neither forecast clearly beat always choosing Echo’s move. Counts include four branches and exclude proposals and grading. These familiar positions help design the next experiment. A rating would require fresh games.

**Next test.** Teach Echo what its value features will look like after one reply. Compare a scalar forecast, the scalar plus 31 other feature directions, and shuffled features. Keep the parent as a fourth control. The [experimental move scorer](../../benchmarks/models/future_value.py) uses a temporary 32 by 32 matrix. Its scalar correction folds into the existing last layer, leaving 469,142 weights. [Tests](../../tests/models/test_future_value.py) check that the exported player reproduces the correction. We have yet to train it or test its strength.

[Hindsight self-distillation](https://arxiv.org/abs/2611.25777) uses later observations to teach a policy that sees only the present. [Research on searchless chess](https://arxiv.org/abs/2608.27757) motivates testing actual games against a frozen rival. For our test, keep replies hidden at play time and reserve a third rival and fresh opening families for grading.
