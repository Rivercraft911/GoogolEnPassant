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

## Where did the gap widen?

The [development panels](../../benchmarks/results/v63-size-panels.json) show a larger advantage for Book on complete puzzle lines at 10M than at 1M. The difference in gains across that span was +2.17 points (95% interval +1.52 to +2.82). In the second half of training both gained about five points. The difference in endgame gains across the full run was −2.08 points (−8.20 to +3.91).

| Visits | Book puzzles | Blunder puzzles | Gap, points per 100 | Book wins converted | Blunder wins converted |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1M | 57.29% | 55.31% | +1.98 | 59.38% | 50.00% |
| 5M | 68.29% | 64.36% | +3.93 | 63.80% | 62.24% |
| 10M | 73.40% | 69.25% | +4.15 | 79.95% | 72.66% |

These are the familiar 10,000 public puzzles and 256 development wins. All 18 players held all 256 drawn starts. On 8,192 ordinary boards, the advantage in top move agreement changed by +0.18 points (−0.53 to +0.89). The [independent test](rev2-confirmation.md) uses different, harder puzzles and larger endgame panels.

### Who solves the harder puzzles?

The table shows complete solutions at 10M, averaging three runs and rounding to the nearest puzzle. The first four groups count solver decisions and cover the entire file. The rating groups overlap with those rows and with each other. The [paired analysis](../../benchmarks/results/v63-size-difficulty.json) uses the [V23 reference players](sub-million.md#who-leads-on-puzzles) on the same puzzle file.

| Puzzle group | Cases | Blunder | Book | Pawn | L1-long |
| --- | ---: | ---: | ---: | ---: | ---: |
| One decision | 1,936 | 1,878 | 1,907 | 1,920 | 1,933 |
| Two decisions | 4,326 | 3,301 | 3,501 | 3,551 | 3,835 |
| Three decisions | 2,763 | 1,416 | 1,571 | 1,610 | 1,846 |
| Four or more | 975 | 330 | 361 | 383 | 471 |
| **All** | **10,000** | **6,925** | **7,340** | **7,464** | **8,085** |
| Rated 1600+ | 3,778 | 1,587 | 1,790 | 1,812 | 2,225 |
| Rated 2000+ | 1,855 | 489 | 574 | 569 | 774 |

On the 2000+ group, Book rose from 17.56% to 25.61% to 30.96%. Blunder went from 16.75% to 22.41% to 26.34%. Book's lead over Pawn at 10M was only 0.29 percentage points (95% interval −1.44 to +1.99). Across all public puzzles Book trailed Pawn by 1.24 points (0.65 to 1.85) and L1-long by 7.45 (6.84 to 8.05).

From 5M to 10M, Book gained an average of 843 previously missed solutions and lost 332 previously correct ones. It improved by 4.58 percentage points on lines with four or more solver moves and by 1.95 on one-move puzzles. Opponent replies are supplied. These results measure repeated correct decisions on the line and cannot establish a planning depth.

All three 10M Books solved 132 puzzles that L1-long missed. L1-long solved 533 that all three missed. The [breakdown](../training/rev2-size.md#public-puzzle-breakdown) was added after viewing the overall game scores. These results are descriptive and cannot qualify a model.

## What this can tell us about data

The 1M and 5M checkpoints come from a 10M schedule. New boards, optimizer steps and learning rate all change together. The Book runs used a B200 and the Blunder runs used Metal. Seed numbers and within-shard order also differed. The [matched replay experiment](../training/rev2-scaling.md#a-local-test-of-the-value-of-fresh-examples) replaces just the second 5M positions in Blunder's schedule. The [short schedule](../training/rev2-size.md#compare-all-three-sizes-after-a-short-schedule) adds a direct comparison with Holy Hell at the same visit count and on the same hardware.

### Did either player improve on positions it never saw?

**Both did.** We drew 8,192 positions from just beyond the last training block and [checked for overlap](../training/rev2-size.md#do-gains-extend-to-unseen-positions) in four orientations. We measured how closely each player matched the training target on those positions. The measure is KL divergence in nats from the 80/20 target to the player's legal-move probabilities. A value of zero would be an exact match.

| Player | 1M | 5M | 10M | Drop from 5M to 10M (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Book | 0.3924 | 0.2512 | 0.1782 | 0.0730 (0.0707–0.0753) |
| Blunder | 0.4447 | 0.3084 | 0.2340 | 0.0743 (0.0720–0.0767) |

The [three-seed averages](../../benchmarks/results/v63-size-generalization.json) fell by 29.0% for Book and 24.1% for Blunder over the last doubling. The two drops in absolute terms were similar. On a separate sample from the last million rows of training, the drops were larger by 0.0136 nats for Book and 0.0102 for Blunder. Recently trained positions had an advantage. The samples come from different parts of the archive and may differ in difficulty.

### Do the extra visits need to be fresh?

We held the total visits at 10M and changed only Blunder's second half. A positive difference means the model trained on fresh positions came closer to the target.

| Archive sample | Fresh 10M | Twice through 5M | Replay minus fresh (95% interval) |
| --- | ---: | ---: | ---: |
| 4M–5M, seen by both | 0.23507 | 0.22359 | −0.01148 (−0.01263 to −0.01035) |
| 9M–10M, seen only by the fresh fit | 0.22421 | 0.23472 | +0.01051 (+0.00936 to +0.01164) |
| 10M–11M, seen by neither | 0.23402 | 0.23429 | +0.00027 (−0.00089 to +0.00138) |

Each schedule fit its own second half better. On the unseen sample, **repeating 5M examples was competitive with seeing 10M distinct examples**. Fresh Blunder scored [50.39% in the direct match](rev2-scaling.md). Both results support the value of continued training. They leave open whether the effect persists at 30M visits and how to surpass the teacher.

## Does the training recipe transfer to Holy Hell?

**Holy Hell scored 64.06% against its archive control** (95% interval 59.96–67.97%). The 80/20 blend won 98 games, drew 132 and lost 26. All 256 games finished. The players switched colors on 128 development openings, each from a different four-ply family. We counted a draw as half and resampled whole families 20,000 times.

Both [1M fits](../../benchmarks/results/v63-holy.json) used seed 6231, common initial weights, the same 1M boards in the same order and 1,954 updates on Metal. Each model has 9,882,134 weights and makes two passes through four shared blocks. Only the move targets changed. The archive value target stayed fixed. [Training and evaluation](../training/rev2-release-budget.md#holy-hell-at-1m)

| Development measure | Archive | Blend | Change, pp |
| --- | ---: | ---: | ---: |
| Top move agreement, 8,192 positions | 45.12% | 49.37% | +4.25 |
| First puzzle move, 10,000 lines | 66.07% | 74.43% | +8.36 |
| Complete puzzles, 10,000 lines | 53.10% | 63.38% | +10.28 |
| Complete puzzles rated 1600+, 3,778 lines | 26.95% | 35.20% | +8.26 |
| Complete puzzles rated 2000+, 1,855 lines | 15.31% | 21.56% | +6.25 |

The blend solved 1,028 more lines, including a net gain of 116 in the highest rating group. The rating groups overlap. It got 836 more first moves right. The number of lines that started correctly and failed later fell from 1,297 to 1,105. Agreement with the archive improved by 4.25 points (paired 95% interval +3.38 to +5.11). Cross-entropy fell from 1.8082 to 1.6708 nats.

The blend used about 177 seconds of cached teacher inference for these boards. The two fits took 81 minutes of updates together. Only one seed was tested and these cases are familiar. The result supports the target change at a larger size. It does not establish the effect of scaling training to 180M positions.

## Three sizes after a full 1M schedule

With 1M positions per fit, the larger player won each head-to-head match. Holy Hell had 10.1 times as many parameters as Book and scored 56.02% against it. **Book trained on 10M positions scored 68.49% against that same 1M Holy Hell** on a separate set of starts.

The [three fits](../../benchmarks/results/v63-short-plan.json) ran on the same Mac with the same training order, optimizer, batch size and two-pass 80/20 recipe. Each completed a full schedule on 1M positions, including the final learning-rate decay. All used seed 6231. The initial tensors differ with model shape. Each player chose the top legal move in one network call.

| Match | Wins | Draws | Losses | Score | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Holy Hell vs Book | 200 | 317 | 123 | 56.02% | 53.28–58.67% |
| Book vs Blunder | 205 | 311 | 124 | 56.33% | 53.67–58.98% |
| Holy Hell vs Blunder | 236 | 320 | 84 | 61.88% | 59.22–64.53% |

Each row uses both colors on the same 320 development openings. Scores are for the first player with draws worth half. We resampled whole four-ply opening families 20,000 times. With only one fit per size these intervals measure uncertainty across openings. They cannot tell us how consistent the gaps would be across training seeds.

| Player | Weights | Update minutes | vs Pawn (95% interval) | Puzzles solved | Wins converted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blunder | 469,142 | 4.6 | 23.70% (18.55–27.85) | 5,707 | 146 |
| Book | 982,214 | 6.7 | 30.47% (25.98–35.75) | 6,012 | 145 |
| Holy Hell | 9,882,134 | 38.8 | 33.07% (29.00–36.98) | 6,338 | 155 |

The Pawn matches use 192 games per size on the same 96 starts from 50 families. Times cover optimizer updates on the Mac under varying workloads. They exclude preparation and grading. Equal visits cost substantially more for the larger player.

Across the same 10,000 public lines, Holy Hell solved 3.26 percentage points more than Book (paired 95% interval +2.56 to +3.98). Book solved 3.05 points more than Blunder (+2.30 to +3.80). On 256 winning endings, Holy Hell's lead over Book was +3.91 points (−2.73 to +10.94). All three held all 256 drawn positions. We have clear puzzle differences and little evidence of a difference in endgame play.

### Can more positions compensate for a smaller model?

The three finished 10M Books won 268, drew 253 and lost 55 of 576 games against the same 1M Holy Hell. Their combined score was **68.49%** (95% interval 66.16–71.00%). Each seed scored above 67%. We played both colors on the 96 starts used against Pawn, keeping all three Book seeds together within each opening family.

The smaller model won this particular comparison with ten times as many visits. The Book fits also used a B200, different seeds and a longer schedule. The 1M and 10M head-to-head matches used different openings. We cannot attribute the entire change to data volume, estimate Holy Hell's ceiling or tell which player would win if both trained on 10M.

A completed 1M Book also scored 30.47% against Pawn, while the 1M snapshots from the longer schedule averaged 23.00% on the same starts. Training seeds, hardware and learning rates differed. This is a reason to compare a proposed 180M model with the finished 10M Books as well as its own 10M snapshot.

[All 3,072 games and paired panels](../../benchmarks/results/v63-short.json) · [Procedure](../training/rev2-size.md#compare-all-three-sizes-after-a-short-schedule)
