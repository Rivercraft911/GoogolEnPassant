# What extra training buys on public puzzles and endings

From 2M to 10M training positions, Book solved **842 more complete puzzle lines**. On lines that L1-long solved, the net gain was 838. On the remaining 1,915 lines, it was four. This comparison uses a shared seed and familiar data. It cannot isolate the influence of the teacher from puzzle difficulty or architecture.

[Protocol](../training/v64-recovery.md) · [Paired counts and intervals](../../benchmarks/results/v64-recovery.json) · [Match results](v64-laws.md)

## When the teacher misses

The 982,214-weight student takes the highest-scoring move in a single forward call at every turn. Its training target mixes 80% L1-long policy with 20% archive policy. Scoring uses the public ChessBench lines and accepts an alternative final mate. L1-long solved 8,085 of 10,000. Pawn solved 7,459. They both missed 1,561.

| Training positions | Book solved | Book solved, L1 missed | L1 solved, Book missed | Book solved, both rivals missed |
| ---: | ---: | ---: | ---: | ---: |
| 2M | 6,455 | 273 | 1,903 | 136 |
| 4M | 6,931 | 259 | 1,413 | 115 |
| 8M | 7,210 | 276 | 1,151 | 119 |
| 10M | 7,297 | 277 | 1,065 | 121 |

The net total hides turnover. On the lines missed by L1-long, 10M Book solved 62 new puzzles compared with 8M and lost 61 it had solved before. The change of +0.05 percentage points had a paired 95% interval of −1.10 to +1.20. On the 8,085 lines solved by L1-long, 268 gains and 182 losses gave +1.06 points (+0.54 to +1.58).

## When exactly one rival succeeds

The [difficulty comparison](../../benchmarks/results/v64-puzzle-match.json) weights each group to the same distribution of solver turns and 100-point puzzle rating bands. It keeps 65 of 97 cells with at least one puzzle from each side. The results cover 925 of 980 puzzles unique to L1-long and 350 of 354 unique to Pawn.

| Fixed rival that solved the line | 2M Book | 10M Book | Change and paired 95% interval |
| --- | ---: | ---: | ---: |
| L1-long only | 29.64% | 44.25% | +14.61 pp (+11.00 to +18.23) |
| Pawn only | 39.67% | 44.78% | +5.11 pp (+0.14 to +10.08) |

The gain was 9.50 percentage points larger on L1-long's group (+3.46 to +15.68). The two groups **ended almost even**. Book started ten points behind on L1-long's group, so it had more room to improve there. Matching line length and puzzle rating alone leaves this initial difference unexplained. A causal test of the teacher's contribution would vary the training targets on otherwise matched runs.

## Length of the solution

| Decisions by the solver | Lines | 2M Book | 4M Book | 8M Book | 10M Book | Pawn | L1-long |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,936 | 1,841 | 1,881 | 1,893 | 1,907 | 1,920 | 1,933 |
| 2 | 4,326 | 3,084 | 3,322 | 3,434 | 3,466 | 3,544 | 3,835 |
| 3 | 2,763 | 1,247 | 1,412 | 1,535 | 1,549 | 1,610 | 1,846 |
| 4 or more | 975 | 283 | 316 | 348 | 375 | 385 | 471 |

On the longest lines, the solve rate rose from 29.0% to 38.5%. Each turn receives the resulting position after the prescribed reply. This tests repeated accuracy and does not establish how many moves the network can foresee.

## Complete endings

| Player | Wins converted out of 256 | Draws saved out of 256 |
| --- | ---: | ---: |
| 2M Book | 161 | 256 |
| 4M Book | 158 | 256 |
| 8M Book | 206 | 256 |
| 10M Book | 200 | 256 |
| Pawn | 238 | 256 |
| L1-long | 248 | 256 |

Against tablebase replies, 10M Book converted 14 wins missed by 8M and lost 20 conversions. The change was −2.34 points (95% interval −6.64 to +1.95). L1-long missed only eight wins. That subset is too small to estimate progress reliably. Every player saved every draw. A larger independent panel is needed to check the defense of a release candidate.

The main test of performance on teacher misses is 10M to 60M. Both longer schedules remain pending.
