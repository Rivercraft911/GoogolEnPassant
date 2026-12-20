# What extra training buys on public puzzles and endings

From 10M to 60M training positions, Book solved **330 more complete puzzle lines**. It gained 346 on lines L1-long solved and lost 16 on balance on the remaining 1,915. This comparison uses a shared seed and familiar data. It cannot isolate the influence of the teacher from puzzle difficulty or architecture.

[Protocol](../training/v64-recovery.md) · [Paired counts and intervals](../../benchmarks/results/v64-recovery.json) · [Match results](v64-laws.md)

## When the teacher misses

The 982,214-weight student takes the highest-scoring move in a single forward call at every turn. Its training target mixes 80% L1-long policy with 20% archive policy. Scoring uses the public ChessBench lines and accepts an alternative final mate. L1-long solved 8,085 of 10,000. Pawn solved 7,459. They both missed 1,561.

| Training positions | Book solved | Book solved, L1 missed | L1 solved, Book missed | Book solved, both rivals missed |
| ---: | ---: | ---: | ---: | ---: |
| 2M | 6,455 | 273 | 1,903 | 136 |
| 4M | 6,931 | 259 | 1,413 | 115 |
| 8M | 7,210 | 276 | 1,151 | 119 |
| 10M | 7,297 | 277 | 1,065 | 121 |
| 30M | 7,523 | 264 | 826 | 119 |
| 60M | 7,627 | 261 | 719 | 122 |

The [planned 10M to 60M comparison](../training/v64-recovery.md) found **122 gains and 138 losses** on the teacher’s misses. Book retained another 139 solutions. The change was −0.84 percentage points (paired 95% interval −2.51 to +0.84). Where the teacher solved the line, Book gained 539 and lost 193, up 4.28 points (+3.64 to +4.94).

The last doubling contributed 104 net solutions. On lines L1-long solved, 268 gains and 161 losses gave +1.32 points (+0.82 to +1.82). On lines L1-long missed, 76 gains and 79 losses gave −0.16 points (−1.41 to +1.10).

Relative to 10M, the 30M student gained 438 and lost 199 lines that L1-long solved. Its solve rate on that group rose 2.96 percentage points (+2.35 to +3.57). On lines L1-long missed, it gained 90 and lost 103, a change of −0.68 points (−2.09 to +0.73). This interval is consistent with a small improvement or a decline.

The net total hides turnover. On the lines missed by L1-long, 10M Book solved 62 new puzzles compared with 8M and lost 61 it had solved before. The change of +0.05 percentage points had a paired 95% interval of −1.10 to +1.20. On the 8,085 lines solved by L1-long, 268 gains and 182 losses gave +1.06 points (+0.54 to +1.58).

## When exactly one rival succeeds

The [difficulty comparison](../../benchmarks/results/v64-puzzle-match.json) weights each group to the same distribution of solver turns and 100-point puzzle rating bands. It keeps 65 of 97 cells with at least one puzzle from each side. The results cover 925 of 980 puzzles unique to L1-long and 350 of 354 unique to Pawn.

| Fixed rival that solved the line | 2M Book | 10M Book | Change and paired 95% interval |
| --- | ---: | ---: | ---: |
| L1-long only | 29.64% | 44.25% | +14.61 pp (+11.00 to +18.23) |
| Pawn only | 39.67% | 44.78% | +5.11 pp (+0.14 to +10.08) |

The gain was 9.50 percentage points larger on L1-long's group (+3.46 to +15.68). The two groups **ended almost even**. Book started ten points behind on L1-long's group, so it had more room to improve there. Matching line length and puzzle rating alone leaves this initial difference unexplained. A causal test of the teacher's contribution would vary the training targets on otherwise matched runs.

From that nearly equal starting point at 10M, the 30M player reached **54.13%** on L1-long's group (+9.88 points) and **41.87%** on Pawn's group (−2.90 points). The difference in gains was 12.79 points (+7.28 to +18.24). This stronger split persists after matching by length and rating. The sets still differ in other ways.

At 60M, the corresponding rates were **57.81% and 40.19%**. Compared with 10M, the gains were +13.56 and −4.58 points. The difference in gains reached 18.14 points (+11.81 to +24.37). This gives a reason to test a separate learning signal where the teacher is weak. It cannot establish what a new training target would achieve.

## What changes with the training targets?

We can test that difference on the three earlier [V63 Book pairs](rev2-confirmation.md). Within each pair, the 982,214-weight players started from identical parameters and saw the same 10M boards in the same order. The value target was unchanged. The policy used either the archive alone or the usual 80% L1-long blend. The [new comparison](../../benchmarks/results/v64-targets.json) scores both players on the same public cases. It reuses the saved blend scores and grades the three existing archive players on CPU.

| Panel | Cases | Archive | Blend | Blend gain, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| All full puzzle lines | 10,000 | 66.11% | 73.40% | +7.28 pp (+6.76 to +7.81) |
| L1-long solved | 8,085 | 78.24% | 87.05% | +8.81 pp (+8.23 to +9.40) |
| L1-long missed | 1,915 | 14.90% | 15.75% | +0.85 pp (−0.26 to +1.98) |
| Both L1-long and Pawn missed | 1,561 | 9.25% | 9.10% | −0.15 pp (−1.22 to +0.92) |
| Won endings converted | 256 | 64.32% | 79.95% | +15.63 pp (+11.59 to +19.79) |

On lines L1-long missed, the three paired gains were +1.31, +0.47 and +0.78 points. The overall interval still includes zero. The large gains on the full panel and on winning endgames support the blend for pretraining. We have little evidence that the blend helps when neither reference solves the line. The change in targets introduces dense probabilities for previously unscored moves as well as L1-long's preferences. This trial cannot separate those effects.

These are old training runs with a different sample of positions. The intervals resample public cases after averaging the three paired differences. Differences use the unrounded scores.

## Does a larger teacher help where L1-long fails?

At 5M positions, the 469,142-parameter Blunder students trained with BT4 scored [44.80% in 1,280 games](rev2-transfer.md) against matched L1-long students. Both used the same 80/20 policy mix. We [rechecked their public puzzle results](../../benchmarks/results/v64-dense.json) for an offsetting advantage on teacher misses. Each comparison averages the two paired seeds.

| Puzzle group | L1-long student | BT4 student | BT4 gain, 95% interval |
| --- | ---: | ---: | ---: |
| L1-long solved | 78.69% | 74.36% | −4.33 pp (−4.93 to −3.73) |
| L1-long missed | 15.25% | 15.43% | +0.18 pp (−0.97 to +1.33) |
| Both rivals missed | 9.45% | 10.15% | +0.70 pp (−0.48 to +1.86) |

On the 1,915 L1-long misses, the two BT4 students solved one and six more lines than their respective controls. Neither subset of misses shows a clear advantage. This is evidence against swapping the entire dense policy at this Blunder budget. Book and longer schedules remain separate questions.

## Length of the solution

| Decisions by the solver | Lines | 2M | 4M | 8M | 10M | 30M | 60M | Pawn | L1-long |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,936 | 1,841 | 1,881 | 1,893 | 1,907 | 1,919 | 1,926 | 1,920 | 1,933 |
| 2 | 4,326 | 3,084 | 3,322 | 3,434 | 3,466 | 3,585 | 3,618 | 3,544 | 3,835 |
| 3 | 2,763 | 1,247 | 1,412 | 1,535 | 1,549 | 1,643 | 1,693 | 1,610 | 1,846 |
| 4 or more | 975 | 283 | 316 | 348 | 375 | 376 | 390 | 385 | 471 |

On the longest lines, the solve rate rose from 29.0% to 38.5% by 10M. The next 20M positions yielded just one more net solve on those 975 lines. The final doubling added 14 more (47 gains, 33 losses), reaching 40.0%. The change of +1.44 points had a paired interval of −0.41 to +3.18. Each turn receives the resulting position after the prescribed reply. This tests repeated accuracy and does not establish how many moves the network can foresee.

## Complete endings

| Player | Wins converted out of 256 | Draws saved out of 256 |
| --- | ---: | ---: |
| 2M Book | 161 | 256 |
| 4M Book | 158 | 256 |
| 8M Book | 206 | 256 |
| 10M Book | 200 | 256 |
| 30M Book | 230 | 256 |
| 60M Book | 233 | 256 |
| Pawn | 238 | 256 |
| L1-long | 248 | 256 |

Against tablebase replies, 10M Book converted 14 wins missed by 8M and lost 20 conversions. The change was −2.34 points (95% interval −6.64 to +1.95). L1-long missed only eight wins. That subset is too small to estimate progress reliably. Every player saved every draw. A larger independent panel is needed to check the defense of a release candidate.

The 30M player converted 37 wins missed by 10M and lost seven, a gain of 11.72 points (+7.03 to +16.80). The 60M player converted another 14 that 30M missed and lost 11 prior wins, up 1.17 points (−2.73 to +5.08). This interval still allows a loss exceeding the two-point endgame margin. The change from 10M to 60M was +12.89 points (+7.42 to +18.36).
