# Rev 2 before pretraining

**Local training and evaluation are complete.** The first choice for a larger supervised run is Book with 982,214 weights. Each move uses one search-free network call with two passes through four shared blocks. The policy target mixes 80% L1-long and 20% archive probabilities. The value target comes from the archive.

## What we can rely on

| Player | Weights | Positions per fit | Score against matched archive training | Evidence |
| --- | ---: | ---: | ---: | --- |
| [Blunder](rev2-confirmation.md#blunder) | 469,142 | 10M | 59.90% (58.20–61.59%) | 3 seeds, 1,536 games |
| [Book](rev2-confirmation.md#book) | 982,214 | 10M | 61.20% (59.67–62.76%) | 3 seeds, 1,536 games |
| [Holy Hell](rev2-size.md#does-the-training-recipe-transfer-to-holy-hell) | 9,882,134 | 1M | 64.06% (59.96–67.97%) | 1 seed, 256 development games |

Draws count half. The 95% intervals resample openings, keeping both colors and all seeds together. Blunder and Book passed independent tactical and endgame checks. Holy Hell is a larger reference. At equal 1M visits it scored [56.02% against Book](rev2-size.md#three-sizes-after-a-full-1m-schedule). The finished 10M Books scored **68.49% against that 1M Holy Hell**. The larger model has yet to train on 10M in this study.

At 10M, Book scored [50.49% against Pawn and 33.14% against L1-long](rev2-confirmation.md#how-strong-is-book-against-other-players). A [third reasoning pass](rev2-passes.md) slowed play and hurt the 10M models. Training for three passes gave Book 52.73% against two at 1M, below the 55% target. The [replay study](rev2-scaling.md) found no clear advantage in games for fresh examples at 10M. The best data budget remains open.

## Where to resume

Use [the V59 loss panel](rev2-laws.md#which-test-can-we-carry-forward) to measure future progress. The original 10M study's sample overlaps the planned training selection on 8,185 of 8,192 boards. The [shorter training schedules](../training/rev2-laws.md#measure-more-budgets-in-one-run) can test the scaling estimates before continuing to 180M.

1. **Freeze a new test before labeling.** We [selected 180M rows and verified 500K labels](../datasets/rev2-supply.md#how-often-does-the-archive-change-the-teachers-first-choice). The 288 scale openings clear the new selection. [83 overlap within one move](../datasets/rev2-scale-openings.md#can-we-reuse-these-starts-against-the-finished-10m-book) with the finished 10M Book's training set. Reserve families that clear both sets, plus new puzzles and endings.
2. **Review the budget.** The first campaign cost [$36.20 before credits](rev2-cuda.md#what-the-full-gpu-experiments-cost). No further spend is scheduled. Check two compressed 500K blocks and optimizer recovery on a rented GPU under a new limit. The [30M replay comparison](../training/rev2-budget.md#optional-replay-comparison) is optional.
3. **Evaluate pretraining before self-play.** The [proposed 180M run](../training/rev2-scaling.md#proposed-decision-order) starts from scratch. Require 55% against the finished 10M Books, a 95% lower bound above 50%, protected puzzle and endgame scores and independent confirmation. Then test [full-game reinforcement learning](../training/rev2-selfplay.md#proposed-first-learning-experiment) against a frozen parent and a shuffled-outcome control. The earlier [outcome update](rev2-selfplay.md) scored 49.09% against its parent.

[All Rev 2 experiments](rev2-table.md) · [Reproduce the 10M tests](../training/rev2-confirmation.md) · [Three-size protocol](../training/rev2-size.md#compare-all-three-sizes-after-a-short-schedule)
