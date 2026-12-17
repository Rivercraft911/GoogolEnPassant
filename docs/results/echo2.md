# Echo 2. Can a move learn from its rivals?

[Echo](../models/echo.md) scores each move independently after reading the board. **Echo 2 compares every legal move with the alternatives in the same forward pass.** It uses 469,398 weights, 256 more than Echo and just under half of Pawn's 942,057. We trained both players from scratch. The [first release](v27-scale.md) stays unchanged.

## How the comparison works

Imagine that two moves look good for the same reason. A third move might reveal a weakness in just one of them. The [comparison](../../benchmarks/models/echo2.py) learns how evidence for one move should affect another's score. It does this without playing any moves.

1. Echo already builds a 32-number vector for each move. Split it into two halves, a and b.
2. Learn one 16 by 16 matrix W. The margin of move i over j is `(aᵢᵀ W bⱼ − aⱼᵀ W bᵢ) / √32`. Reversing the moves reverses the sign. Each move ties itself.
3. Average the margins against legal rivals, weighted by Echo's initial probabilities. Because the formula is linear in the rival's features, we can average those features once and reuse them for every move.
4. Add that margin to the original score. Training starts with W equal to zero, so the players start with identical predictions. Both sides of the comparison receive gradients, with the averaging probabilities held fixed during backpropagation.

## V52. Should every rival count equally?

Each player saw the same 65,536 [V39 boards](hybrid.md#v39-does-the-teacher-still-help-on-eight-times-the-data) once per seed. The move targets used 80% L1-long probabilities and 20% recorded engine probabilities. The value targets came from the archive. We excluded development and public puzzle placements, including reflections and color reversal.

We used Muon and AdamW for 512 updates of 128 boards, with 32 warmup updates and a linear cooldown over the last quarter. Each seed sets the same common starting weights and shuffle across variants. The table gives means over seeds 5201, 5202 and 5203. A hit means matching any top recorded move on one of 8,192 familiar development boards. Unscored choices count as misses. Lower move loss means more probability on recorded choices.

| Player | Weights | Move loss ↓ | Hits / 8,192 | Training boards/s |
| --- | ---: | ---: | ---: | ---: |
| Echo | 469,142 | 2.22590 | 2,862.3 | 4,221 |
| Echo 2, equal rival weights | 469,398 | 2.23278 | 2,843.0 | 4,213 |
| Echo 2, policy weights | 469,398 | 2.21680 | 2,884.7 | 4,215 |
| Echo 2, centered features (V53) | 469,398 | 2.21206 | 2,862.3 | 4,089 |

We required a mean improvement of 0.010 nats, lower loss on at least two seeds, a paired 95% interval below zero for the loss change, and no more than a 0.2 percentage point drop in hits. **Policy weighting missed the loss target**, improving by 0.00910 nats. The hit changes were +35, −19 and +51. Equal weighting did worse than Echo on average.

## V53. Can we make the comparison more consistent?

Turning off just the new matrix changed 25, 6 and 1,310 decisions in the three policy-weighted runs. We tried subtracting the mean legal move vector on each board and dividing by the root mean square of the differences, adding 0.0001 to the variance. Only the comparison uses these centered features.

| Seed | Changed choices when enabled | Extra hits vs disabled | Extra hits vs original Echo |
| --- | ---: | ---: | ---: |
| 5201 | 715 | +49 | +46 |
| 5202 | 780 | +28 | −61 |
| 5203 | 619 | +16 | +15 |

Centering passed the loss and hit thresholds. It also helped loss on all three seeds when compared with the same trained model with the matrix disabled. Against Echo, loss improved by 0.01384 nats (paired 95% interval 0.00887 to 0.01886), and both players matched exactly 8,587 top choices across the three runs. This follow-up reused the seeds that motivated the change.

## V54. Does it work on three new seeds?

**Centered Echo 2 earned a larger trial.** We froze the recipe and fitted six fresh players with the same training and development boards. Each pair started with identical shared weights. We required the V52 thresholds, lower loss with the comparison enabled on at least two seeds, and a positive lower confidence bound for the separate engine comparison to claim an engine gain.

| Seed | Echo loss ↓ | Echo 2 loss ↓ | Extra hits / 8,192 | Echo points / 100 | Echo 2 points / 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5401 | 2.26561 | 2.23923 | +26 | 42.39 | 44.11 |
| 5402 | 2.24966 | 2.19990 | +47 | 42.96 | 43.35 |
| 5403 | 2.26137 | 2.25575 | +19 | 42.57 | 43.31 |
| Mean | **2.25888** | **2.23163** | **+30.7** | **42.64** | **43.59** |

Stockfish 19 evaluated each player's first choice at 4,096 nodes on 1,024 development positions. The players chose freely among legal moves. We took boards 2,049 through 3,072 in the fixed shuffle with seed 270042, separate from the earlier [V27](v27-scale.md) and [V42](teachers.md) engine panels. Across the three pairs, 6,144 choices required 1,929 unique scores. Echo 2 gained **0.95 expected points per 100** (95% interval +0.40 to +1.50).

Move loss fell by 0.02725 nats (0.02212 to 0.03254). Hits rose from 34.50% to 34.88%, with an uncertain difference of +0.37 percentage points (−0.08 to +0.83). Many legal choices lack archive scores. Against its own weights with the comparison disabled, Echo 2 improved loss on all three seeds. Training speed averaged 4,197 boards/s against Echo's 4,241 on one M4 Pro.

All intervals use 10,000 paired board resamples after averaging across seeds. They omit the uncertainty from retraining and choosing variants. The boards were familiar, and we measured early learning. Full games, puzzle scores and strength relative to the 61M release remain open. The next test should compare both designs at one million training positions with independent evaluation boards.

[V52 and V53 measurements](../../benchmarks/results/v52-echo2.json) · [V54 confirmation](../../benchmarks/results/v54-echo2.json)

The [next set of trials](echo2-speed.md) measures how much Echo 2 can learn within a fixed training budget on one Mac.

## Reproduce the pilot

The [trainer](../../benchmarks/training/echo2.py) reads a labeled training NPZ with an extra float32 `mixed` array aligned to the legal moves. Each row sums to one with zero mass on padding. The development file uses archive labels only. The [reporter](../../benchmarks/reporting/echo2.py) reloads checkpoints, verifies predictions and repeats grading with the new matrix disabled.

```sh
python -m benchmarks.training.echo2 --train "$TRAIN" --dev "$DEV" --out "$RUNS" --centered
python -m benchmarks.reporting.echo2 --runs "$RUNS" --dev "$DEV" --out "$REPORT" --centered
```

The commands fit all four variants together. In the original experiment V53 added three fits and replayed the nine existing V52 checkpoints. Keep each checkpoint with its JSON record. The three Echo 2 variants share parameter shapes and require the matching inference settings.
