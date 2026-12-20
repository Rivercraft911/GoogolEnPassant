# Did extra weight on teacher disagreements help?

**Keep the original 80/20 blend.** Focus scored 52.60% against ordinary Book and 50.26% against Uniform. Neither interval excluded a tie. Win conversion improved, but the change in move quality on teacher disagreements was too small to establish a benefit.

[Design and commands](../training/v64-focus.md) · [Results and receipts](../../benchmarks/results/v64-focus.json) · [Original move grades](v64-quality.md)

## Matched training

All three 982,214-weight players started from the same 7.5M checkpoint and finished the same 10M schedule. Each uses two traversals and picks its highest-scoring legal move without search. On 487,999 of the final 2.5M training boards the blend and L1-long preferred different moves. Focus moved half of the probability on all other moves to the blended favorite on those boards. Uniform spread the same total adjustment over every board. Neither treatment changed the top training move.

Across the five blocks, Focus moved 159,037.2708 units of probability and Uniform moved 159,037.2701. Both completed 4,885 updates with the same permutations. Training took 910.85 and 896.53 seconds, respectively. Editing the labels added 1.39 and 1.31 seconds. Other evaluation work overlapped part of Focus. Both variants used the existing label cache.

## Games and static checks

Each pairing used 192 development games across 96 starts and 50 four-ply families. Each opening was played from both sides. Draws earned half a point. The 95% intervals resample families for games and individual positions or lines for other measures. The players share a single training seed, 6411.

| Player | KL to original target | Full lines / 10,000 | Won endings / 256 | Draws held / 256 | vs L1-long | vs Pawn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0.17762 | 7,297 | 200 | 256 | 32.55% | 47.66% |
| Focus | 0.18389 | 7,263 | 208 | 256 | 29.95% | 49.48% |
| Uniform | 0.18260 | 7,297 | 201 | 256 | 29.17% | 47.40% |

| First player vs second | Wins / draws / losses | Score | 95% interval |
| --- | ---: | ---: | ---: |
| Focus vs ordinary | 53 / 96 / 43 | 52.60% | 48.42–57.09% |
| Uniform vs ordinary | 43 / 101 / 48 | 48.70% | 44.05–52.93% |
| Focus vs Uniform | 50 / 93 / 49 | 50.26% | 44.83–55.56% |

Focus gained 3.13 percentage points of win conversion (+0.39 to +6.25). It lost 0.34 points of complete puzzle accuracy (−0.66 to −0.03). Although that loss stayed within the one-point margin, the main match missed the 55% requirement. Its change against L1-long was −2.60 points (−8.61 to +3.33) and against Pawn +1.82 (−6.14 to +9.26).

## Which moves changed?

On the 1,663 V59 boards where the two favorites differ, Focus picked the blended favorite three more times than ordinary Book. Most of the reduction in L1-long choices went to other moves.

| Player | L1-long favorite | Blended favorite | Another move |
| --- | ---: | ---: | ---: |
| Ordinary | 900 | 328 | 435 |
| Focus | 882 | 331 | 450 |
| Uniform | 902 | 318 | 443 |

Stockfish 19 graded selected moves offline at 4,096 and 16,384 nodes. We reused the original 15,390 graded moves and added 66 for Focus and 19 for Uniform. At 16,384 nodes, Focus gained **0.07 expected points per 100 decisions** over ordinary Book on disagreements (−0.21 to +0.35) and 0.17 over Uniform (−0.09 to +0.43). Across all 8,192 decisions, Focus gained 0.008 over ordinary Book (−0.096 to +0.111). These tests give little support to sharpening the existing favorite during the final quarter. They leave open whether a different target from the start would help.

## Did the intended preference move?

The [probability measurements](../../benchmarks/results/v64-probability-focus.json) show a small shift in the intended direction. Margin means probability on the blended favorite minus probability on L1-long’s favorite. The mean target margin before either adjustment was +9.10 percentage points on the disagreements.

| Policy at 10M | Probability on blended favorite | Probability on L1-long favorite | Margin | Mean absolute error in margin |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 19.26% | 27.92% | −8.66 pp | 20.62 pp |
| Focus | 19.37% | 27.77% | −8.40 pp | 20.55 pp |
| Uniform | 19.55% | 29.23% | −9.68 pp | 22.30 pp |

Focus improved the margin by +0.26 points versus ordinary Book [+0.12, +0.40]. The larger +1.28 gain versus Uniform [+1.11, +1.44] came mostly from Uniform increasing confidence in L1-long. Against ordinary Book the mean absolute error in the margin changed by −0.07 points [−0.22, +0.08]. On the [343 flagged disagreements](v64-probability.md), Focus chose the blended favorite 80 times, compared with 79 for ordinary Book and 78 for Uniform.
