# Does Book pull ahead as training grows?

**Book led at all three checkpoints. Both sizes kept improving.** From 5M to 10M visits Book gained 8.68 percentage points against Pawn and Blunder gained 8.33. The difference in gains was +0.35 points, with a 95% interval from −4.96 to +5.88. We have a reason to train both longer and little evidence that either has reached its limit.

[Method](../training/rev2-size.md) · [Frozen checkpoints and opening sets](../../benchmarks/results/v63-size-plan.json) · [All 9,216 games in aggregate](../../benchmarks/results/v63-size-games.json) · [Independent 10M results](rev2-confirmation.md)

Both sizes used ordinary Echo with two shared passes and the same 80% L1-long and 20% archive policy. Book has 982,214 parameters and Blunder 469,142. The three runs of each saw the same training rows once. Each model made one network call per move and took its top legal choice without search.

## Head-to-head play

The primary test was the change in Book's score from 1M to 10M. The score rose **1.09 percentage points** (95% interval −1.12 to +3.31). The changes within the three seed pairs were +3.52, −3.44 and +3.20 points. We cannot establish that Book's lead widened.

| Training visits per player | Book wins | Draws | Blunder wins | Book score | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1M | 630 | 938 | 352 | 57.24% | 55.65–58.80% |
| 5M | 615 | 956 | 349 | 56.93% | 55.34–58.57% |
| 10M | 623 | 994 | 303 | 58.33% | 56.82–59.82% |

Each row uses the same 320 openings, both colors and three seed pairs. A win is one point and a draw half. All games finished. Intervals resample opening families with all seeds and checkpoints together. They describe variation across openings for these trained weights.

## Against the same Pawn

| Visits | Book | Blunder | Gap, points per 100 | 95% interval on gap |
| --- | ---: | ---: | ---: | ---: |
| 1M | 23.00% | 19.36% | +3.65 | +0.19 to +7.13 |
| 5M | 41.32% | 31.77% | +9.55 | +4.91 to +14.26 |
| 10M | 50.00% | 40.10% | +9.90 | +6.19 to +13.54 |

Each score uses 576 games on the same 96 starts from 50 opening families. All games finished. The 10M scores differ slightly from the independent results of 50.49% and 41.34%, which use 256 starts apiece.

| From 5M to 10M | Change, points per 100 | 95% interval |
| --- | ---: | ---: |
| Book against Pawn | +8.68 | +4.38 to +13.12 |
| Blunder against Pawn | +8.33 | +4.69 to +11.96 |
| Difference in gains against Pawn | +0.35 | −4.96 to +5.88 |
| Book against Blunder | +1.41 | −0.81 to +3.65 |

Over the entire 1M to 10M span Book gained 6.25 points more against Pawn than Blunder did (+1.08 to +11.21). Most of that difference appeared before 5M. At 1M both players scored near 20% against Pawn. Scores against a strong fixed opponent can compress when both challengers lose frequently. The head-to-head games directly test which size would win.

## What this can tell us about data

The 1M and 5M checkpoints come from a 10M schedule. New boards, optimizer steps and learning rate all change together. The Book runs used a B200 and the Blunder runs used Metal. Seed numbers and within-shard order also differed. The [matched replay experiment](../training/rev2-scaling.md#a-local-test-of-the-value-of-fresh-examples) replaces just the second 5M positions in Blunder's schedule. The [short schedule](../training/rev2-size.md#compare-all-three-sizes-after-a-short-schedule) adds a direct comparison with Holy Hell at the same visit count and on the same hardware.
