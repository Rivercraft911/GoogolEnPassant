# Blunder, Book and Holy Hell

The working names describe player sizes. Each player selects a legal move directly from the board, without a search tree. The experiment starts with the smallest player and tests whether its best design still works at larger widths.

| Player | Weights | Width | Attention heads | Purpose |
| --- | ---: | ---: | ---: | --- |
| Blunder | 469,142–469,238 | 96 | 4 | Stay below half of Pawn's 942,057 weights |
| Book | 982,214–982,358 | 144 | 6 | Test what extra capacity buys below one million |
| Holy Hell | 9,882,134–9,882,614 | 480 | 20 | Test the same design at scale before trying it as a teacher |

All three use four distinct board blocks, 24 channels per attention head and the same [two-read move scorer](../models/echo.md). The number of times we run a block changes computation without adding a copy of its parameters.

## Five ways to train Blunder

| Variant | Board blocks at inference | Experiment |
| --- | --- | --- |
| Once | A B C D | Run each block once |
| Echo | A B C D A B C D | Run the whole sequence twice |
| Staged | A B C D A B C D | Start from the exact 500K Once checkpoint, including optimizer buffers |
| Hinge | A B C B C D | Learn how strongly to apply the second B C update |
| Streams | A B C D A B C D | Read a separate trace of earlier updates |

[Hinge](../../benchmarks/models/hinge.py) starts with the same predictions as Once. After processing B C, call the current representation x. Run B C again to get y. Pass x + tanh(g) × (y − x) to D. Each channel has one coefficient in g. Even when the coefficient is zero, Hinge pays for both extra calls. [Streams](../../benchmarks/models/stream_echo.py) adds 20 scalar weights.

## Selection protocol

The [earlier short runs](../results/scale-screen.md) favored Once. Here we give all five variants a million training positions per seed, using 2701, 2702 and 2703. A local legal-move Pawn control uses 2701. The two finalists continue to five million on 2701 and 2702. They see the same shuffled boards within each half-million. The control continues to five million on 2701.

- Use 512 boards per update with one short final batch per shard. Warm up for 256 updates. Use Muon at 0.02 for block matrices and AdamW at 0.003 elsewhere. Keep master weights in FP32. Use BF16 for the blocks and template projection, with [split attention projections](../../benchmarks/training/split_qkv.py).
- Score policy cross-entropy over all legal moves on 8,192 development boards. Separately, force the players' choices on 1,024 presampled boards using Stockfish 19 at 4,096 nodes per move. Score from the mover's perspective with a draw worth half a point.
- Keep variants within 0.02 nats of the lowest mean cross-entropy. Take the highest mean engine score among them. If another eligible variant trails by at most 0.5 points per 100 boards and the paired 95% interval includes zero, take the fastest in that group. The paired bootstrap samples boards after averaging matched seeds. This is a practical selection rule. It does not establish equivalence.
- For the other finalist, keep the engine leader if the speed rule displaced it. Otherwise keep the remaining player with the lowest cross-entropy. Repeat the same ranking at five million. Exclude Pawn from both decisions.

The public puzzles and game results are reported separately. A large gain on puzzles still needs confirmation in games.

## Selecting the batch size

On the M4 Pro we timed 8,192 training positions per configuration after four warmup updates, then repeated the configurations in reverse order. The table gives mean boards per second over those two trials. The split changes how the attention projection is unpacked and differentiated. We chose 512 boards per batch for the matched comparisons.

| Encoder | Batch | Original | Split | Speed gain |
| --- | ---: | ---: | ---: | ---: |
| Echo | 256 | 4,261 | 4,643 | 9.0% |
| Echo | 512 | 4,287 | 4,758 | 11.0% |
| Echo | 1,024 | 4,222 | 4,716 | 11.7% |
| Once | 512 | 7,613 | 8,502 | 11.7% |

Run `python -m benchmarks.training.throughput "$SHARD" --compare-projections` to repeat the [timings](../../benchmarks/results/v27-throughput.json). They exclude loading, warmup and evaluation. These short runs measure speed only. Larger batches make fewer updates for the same number of examples.

## Longer run

Continue the selected 2701 checkpoint with its optimizer state intact. Set the endpoint from recent throughput before the learning rate begins to decay. Reduce the rate linearly over the final quarter of the scheduled updates. Save full optimizer and player checkpoints every 500,000 positions. Blunder has up to 61M distinct training rows available, including the 1M screen. Book gets up to 30M. Holy Hell gets a short 1M comparison.

The [wider players](../../benchmarks/models/widen.py) use the selected block sequence with freshly initialized weights. Parameter counts, examples seen, and training seconds are separate measurements.

The data preparation filters impossible material and checks the public puzzle positions, development positions and their immediate children against training placements, including mirrored files and swapped colors with reflected ranks. The 1M screen and 60M continuation come from disjoint source rows. This check cannot exclude every deeper transposition or overlap in the training histories of released models.

## V47. What fits in half an hour?

**Holy Hell had the lowest move loss after one million positions. Blunder had the lowest loss under the same training clock.** We used the 1,812.32 seconds that Holy Hell took to train on 1M positions as a budget for each player. We took the latest saved checkpoint within that budget. The clock includes training updates on one M4 Pro and excludes loading data, writing checkpoints and grading.

| Player | Weights | Loss at 1M ↓ | Positions within budget | Seconds used | Loss within budget ↓ | Best move hits / 8,192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blunder | 469,142 | 1.98072 | 8M | 1,706.09 | 1.76694 | 3,816 |
| Book | 982,214 | 1.94941 | 5M | 1,760.67 | 1.78248 | 3,823 |
| Holy Hell | 9,882,134 | 1.89816 | 1M | 1,812.32 | 1.89816 | 3,484 |

At 5M positions each, Book beat Blunder by 85 hits and lowered loss by 0.03794 nats. With the same time budget, Blunder saw three million more positions and lowered loss by 0.01554 nats relative to Book. The paired 95% interval for that reduction ran from 0.00450 to 0.02655.

The seven-hit gap is fragile. Book gained 709 choices and lost 702 against Blunder, a difference of +0.09 percentage points with an interval of −0.83 to +0.96. Blunder's next checkpoint missed the cutoff by 0.63 seconds. At that point it led Book by 12 hits.

The [paired comparisons](../../benchmarks/results/v47-size.json) use the same 8,192 development boards and training seed 2701. A hit matches any best recorded move. The intervals resample whole boards 10,000 times and omit variation across training runs. This exploratory comparison uses one machine, one board order and a common long training schedule. It measures early predictions. Games and longer runs are separate tests.

## V51. Does Book catch up in two hours?

**Blunder had lower move loss after 30 minutes. Book had lower loss after two hours.** At the two-hour cutoff the 982,214-parameter Book had processed 19M positions. The 469,142-parameter Blunder had processed 33.5M. They spent 7,102 and 7,113 seconds on training updates respectively. Both were still at their full learning rates.

| Time limit | Book positions | Blunder positions | Book loss ↓ | Blunder loss ↓ | Book hits | Blunder hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 min | 5M | 8M | 1.78248 | 1.76694 | 3,823 | 3,816 |
| 60 min | 9.5M | 16.5M | 1.72446 | 1.72687 | 4,016 | 3,990 |
| 90 min | 14M | 25M | 1.68746 | 1.69250 | 3,989 | 4,057 |
| 120 min | 19M | 33.5M | 1.66557 | 1.69018 | 4,099 | 4,029 |

At two hours Book reduced loss by 0.02461 nats relative to Blunder, with a paired 95% interval of 0.01428 to 0.03504. Using the previous checkpoint for each gave a similar reduction of 0.02472. Book matched a best recorded move on 70 more boards, but the interval for that difference ranged from −0.05 to +1.77 percentage points. Game strength remains a separate question.

We set the two-hour comparison after inspecting the first 75 minutes of both runs and all of Blunder's run. The [six time limits and paired checks](../../benchmarks/results/v51-training-time.json) use the last saved checkpoints within each limit, one M4 Pro, one training seed and the same 8,192 development boards. The intervals resample boards 10,000 times. They omit variation from retraining and selection.

## Why Echo trained longer

Streams led by 0.26 engine points per 100 boards after 5M positions. The paired 95% interval for that lead ran from −0.23 to +0.75. The speed rule selected Echo at 4,698 boards per second against 4,455 for Streams.

## Puzzle scores at the same number of positions

At 10M training positions, Book solved 6,438 full lines and Blunder solved 6,093. At 30M, Book solved 7,072 and Blunder solved 6,338. Book had finished reducing its learning rate at 30M. Blunder was still training at full rate and went on to solve 6,879 after 61M. We cannot attribute the 734-puzzle gap at 30M to model size alone.

The [release report](../results/v27-scale.md) lists the 33 checkpoints we tested on puzzles and the results of 21 matches. The [aggregate](../../benchmarks/results/v27-scale.json) includes training times and paired results.

## Recheck a checkpoint

Use the [evaluation command](../../benchmarks/evaluation/family_eval.py) with a player file and its companion JSON record. The record must identify the inference policy, parameter count, number of training positions and weights digest. A checkpoint with the wrong pass count can load successfully and play differently.

```sh
python -m benchmarks.evaluation.family_eval --weights "$PLAYER" --puzzles "$PUZZLES" --out "$RESULTS"
```

For games, add `--opponent "$OTHER" --openings "$BOOK" --pairs 64`. The command expects a JSON list of opening objects with a `uci` move array. Keep the player files, games and raw data outside Git.
