# Can averaged checkpoints stand in for a finished Book?

Averaging recovered **72.25% of the loss penalty at 10M and 84.58% at 30M**. The remaining error exceeded the [preset tolerance](../training/v64-merge.md) both times. Keep the original decay for measuring intermediate players.

## Matched 10M comparison

All three 982,214-parameter players used seed 6411 and saw exactly the same 10M boards in the same order. The finished player reduced its learning rate over the last 2.5M. The raw checkpoint kept training at the high rate on the 30M schedule. The average combines the shared 7.5M state with the next five half-million checkpoints. Each player chooses moves in one greedy forward call with two traversals.

| At 10M | Policy KL, nats | Complete puzzles | Won endings | Draws held | vs L1-long | vs Pawn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Finished | 0.17762 | 7,297 | 200 | 256 | 32.55% | 47.66% |
| Raw | 0.20714 | | | | | |
| Averaged | 0.18581 | 7,227 | 198 | 256 | 30.99% | 51.30% |

The [paired comparison](../../benchmarks/results/v64-merge-10m.json) on 8,192 V59 boards puts the extra KL at 0.00819 nats (+0.00717 to +0.00922). Its upper bound needed to be at most 0.002. Copying the five states took 0.11 seconds and 41 MB. Reconstructing and publishing weights took 0.10 seconds. Neither timing includes validation or games.

Against the finished 10M player the average scored **47.92%** (42 wins, 100 draws, 50 losses). The 95% interval across 50 opening families was 43.47–52.84%. Its lower bound missed the 45% requirement. The additional 384 games against the two fixed rivals gave paired changes of −1.56 points against L1-long (−8.33 to +4.57) and +3.65 against Pawn (−2.82 to +10.15). The complete puzzle change was −0.70 points (−1.10 to −0.30) and the win conversion change was −0.78 (−5.86 to +4.30). Both lower bounds missed the respective tolerances.

## Matched 30M comparison

The [second comparison](../../benchmarks/results/v64-merge-30m.json) starts from the 22.5M shared optimizer state. It uses fifteen further checkpoints on the 60M path. Copying those states took 0.14 seconds and 123 MB. Constructing the averaged model took 0.22 seconds. It required no extra training.

| At 30M | Policy KL, nats | Complete puzzles | Won endings | Draws held | vs L1-long | vs Pawn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Finished | 0.14545 | 7,523 | 230 | 256 | 36.20% | 54.17% |
| Raw | 0.16830 | | | | | |
| Averaged | 0.14897 | 7,536 | 229 | 256 | 35.94% | 54.43% |

The averaged model looks close on both fixed rivals. Yet against the finished 30M player it scored **45.05%** with 38 wins, 97 draws and 57 losses. The interval was 40.18–49.50%. The direct lower bound missed 45% and the lower bounds against both fixed opponents missed −5 points. The paired change was +0.13 points on puzzles (−0.21 to +0.47) and −0.39 on win conversion (−3.52 to +2.73).

The extra KL was 0.00353 nats (+0.00290 to +0.00416). That is about 29% of the [measured 30M to 60M drop](v64-laws.md#60m-result). Using this shortcut at 30M would overstate the gain from the last doubling.
