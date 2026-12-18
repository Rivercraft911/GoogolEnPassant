# Does training on later moves reward the right outcomes?

**Keep this update out of the larger run.** Blunder trained on correct outcomes scored exactly the same 269.5 points as Blunder trained on shuffled outcomes. The [development rule](../training/rev2.md#can-the-rest-of-a-game-teach-more-than-its-first-decision) required a lower 95% score bound above 50% against Blunder and better play than both controls before collecting more games.

## Free play against the frozen parent

| Target | Order 6161 | Order 6162 | Score | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Terminal outcome | 53.13% | 52.15% | 52.64% | 50.68–54.69% |
| Value after a reply | 52.93% | 51.17% | 52.05% | 50.10–54.10% |
| Shuffled outcome | 51.95% | 53.32% | 52.64% | 50.49–54.88% |

Each fit played the same 128 development openings with both colors. Both training orders give 512 games per row. All 1,536 games finished within 320 plies after the opening. Each player chose the highest-scoring legal move greedily, with queen promotions and no search. The referee claimed available draws.

| Terminal minus control | Order 6161 | Order 6162 | Mean | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Value after a reply | +0.20 pp | +0.98 pp | +0.59 pp | −1.56 to +2.83 |
| Shuffled outcome | +1.17 pp | −1.17 pp | 0.00 pp | −2.34 to +2.54 |

The gains are percentage-point differences against the same opponent. We subtracted each control's score within opening and shuffle. Each interval uses 20,000 paired bootstrap draws of whole opening families after averaging colors and shuffles. All 128 positions after four plies are distinct. The intervals describe variation across these starts for these fits. They do not cover a fresh parent, new training games, other opponents or model selection on this familiar book.

## Regression checks

| Target | Mean cross-entropy | Hits / 8,192 | Puzzles / 10,000 | Wins converted / 256 | Draws held / 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 1.614437 | 4,202 | 6,879 | 187 | 256 |
| Terminal | 1.614377 | 4,208 | 6,880.5 | 186 | 256 |
| Reply | 1.614602 | 4,204.5 | 6,884.5 | 185.5 | 256 |
| Shuffled | 1.614188 | 4,204 | 6,875 | 185.5 | 256 |

The table averages both orders. On ordinary development boards, ties for the best recorded move count as hits. Puzzles require the full public solution. The V60 extra endgames use fixed Syzygy replies with seed 6002. All games ended by ply 200, the shorter of the two caps. Draw holding was already at the ceiling. Resampling paired cases gave 95% intervals of −0.13 to +0.16 percentage points for terminal’s puzzle gain over the parent and −1.95 to +0.98 for conversion.

## What changed

Start from released Blunder, a 469,142-parameter two-pass model trained on 61M boards. The [forced-choice study](rev2-consequences.md) provided 16,384 logged continuations from 4,096 decisions. Drop the forced proposal and Book's moves. The frozen policy reproduced all 533,214 sampled actions at temperature 0.65, including 21,540 positions with one legal move. These are correlated decisions from fixed games.

The [update](../../benchmarks/training/rev2_returns.py) subtracts the frozen value before each move from its target. Terminal uses the mover’s final points. Reply uses the frozen value two plies later, or final points if the game ended sooner. Shuffled permutes entire outcomes within rival and starting material group once with seed 6160. Each target used the same row order within seed. We clipped the probability ratio to 0.8–1.2 in the policy objective and added the forward KL divergence from the frozen policy at temperature one with weight one. One CPU pass of FP32 Adam at 0.00001 with batch 128 took 4,166 steps per fit.

## Replay

Use the original SSD records and project environment from the checkout.

```sh
export PYTHONPATH=src:. TMPDIR="$PWD/../work/tmp"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 ../work/.venv/bin/python -B -m benchmarks.reporting.rev2_returns \
  --work ../work --out ../work/v61/summaries/return-games.json
```

The [grader](../../benchmarks/reporting/rev2_returns.py) verifies checkpoint hashes, training orders and match histories, and replays the endgame records. The first five match manifests omit the arm. Each pins the full model record that names it. The sixth includes it directly. The [results](../../benchmarks/results/v61-returns.json) omit wall time because the last fit was paused. Only development cases were used.
