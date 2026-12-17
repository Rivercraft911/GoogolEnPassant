# Blunder, Book and Holy Hell

**All three players in [release 1.0.0](../results/v27-scale.md) use Echo.** They run the same four board blocks twice, then [score each legal move](../models/echo.md) without a search tree. The larger players have wider blocks and more attention heads, with 24 channels per head.

| Player | Parameters | Width | Heads | Training positions | Full puzzles / 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blunder | 469,142 | 96 | 4 | 61M | 6,879 |
| Book | 982,214 | 144 | 6 | 30M | 7,072 |
| Holy Hell | 9,882,134 | 480 | 20 | 1M | 5,196 |

Blunder fits under half of Pawn’s 942,057 parameters. Book solved the most public puzzles. Holy Hell only had a short trial, so its score tells us little about how well it might play after longer training. [Echo 2](../results/echo2.md) is a later experiment with a different move scorer.

## Five ways to train Blunder

V27 tested five designs at width 96. Each letter is a distinct block. Repeating a letter reuses its weights.

| Variant | Blocks at inference | What changed |
| --- | --- | --- |
| Once | A B C D | One pass through the board |
| Echo | A B C D A B C D | Two passes from the start |
| Staged | A B C D A B C D | Switched from Once after 500,000 positions, keeping optimizer state |
| [Hinge](../../benchmarks/models/hinge.py) | A B C B C D | Learned how much of the second B C update to keep |
| [Streams](../../benchmarks/models/stream_echo.py) | A B C D A B C D | Kept a separate trace of earlier updates |

Hinge starts with Once’s predictions. Given the first B C output `x` and the second `y`, it sends `x + tanh(g) × (y − x)` to D. It learns 96 coefficients and always computes both updates. Streams adds 20 weights.

## Selection protocol

**Echo won the speed tie.** At 5M positions Streams led by 0.26 Stockfish points per 100 boards. The paired 95% interval ran from −0.23 to +0.75. Echo trained 5.46% faster. We used the same rule at both stages.

1. Give each design 1M positions per seed (2701, 2702 and 2703). Match the shuffle within each 500,000-row shard. Continue two finalists to 5M on seeds 2701 and 2702. Local Pawn trained on 2701 as a reference and could not advance.
2. Keep designs within 0.02 nats of the lowest mean move loss on 8,192 development boards. On 1,024 presampled boards, force each choice with Stockfish 19 at 4,096 nodes per move. A draw earns half a point.
3. Select the engine leader unless a faster eligible player trails by at most 0.5 points per 100 and the paired 95% interval includes zero. Then take the fastest in that group. Resample boards after averaging matched seeds.
4. At 1M, also advance the engine leader if speed displaced it. Otherwise take the remaining player with the lowest loss. Keep public puzzles and games separate from selection.

We continued Echo seed 2701 with its optimizer state. [Book and Holy Hell](../../benchmarks/models/widen.py) started from fresh weights. The [release report](../results/v27-scale.md) covers 33 puzzle evaluations and 21 matches. The [aggregate](../../benchmarks/results/v27-scale.json) records times and paired scores.

## Training settings

- **Data.** Blunder’s [archive targets](training.md) came from disjoint 1M and 60M pools. We filtered impossible material and checked for overlap with public puzzle and development placements and their immediate children, including reflections and color swaps. Deeper transpositions and shared game histories remain possible.
- **Updates.** Use 512 boards per batch with a short final batch per shard. Warm up for 256 updates. Use Muon at 0.02 for block matrices and AdamW at 0.003 elsewhere. Keep master weights in FP32 and use BF16 for the blocks and template projection. Reduce rates linearly over the last quarter. Save weights and optimizer state every 500,000 positions.
- **Throughput.** [Splitting the attention projections](../../benchmarks/training/split_qkv.py) raised Echo from 4,287 to 4,758 boards/s at batch 512 on an M4 Pro. The [timings](../../benchmarks/results/v27-throughput.json) averaged two runs of 8,192 boards in opposite configuration orders, excluding four warmup updates, loading and grading. Repeat with `python -m benchmarks.training.throughput "$SHARD" --compare-projections`.

## V47. What fits in half an hour?

We measured move loss on 8,192 development boards. A hit matches any top recorded move. Holy Hell had the lowest loss at 1M positions. Blunder had the lowest loss given the same time. We used Holy Hell’s 1M training time as the limit, then took the latest saved checkpoint for each player.

| Player | Move loss at 1M ↓ | Positions within 1,812.32 s | Seconds used | Move loss ↓ | Hits / 8,192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blunder | 1.98072 | 8M | 1,706.09 | 1.76694 | 3,816 |
| Book | 1.94941 | 5M | 1,760.67 | 1.78248 | 3,823 |
| Holy Hell | 1.89816 | 1M | 1,812.32 | 1.89816 | 3,484 |

At 5M positions each, Book led Blunder by 85 hits. With equal time its lead fell to seven. Blunder’s next checkpoint missed the cutoff by 0.63 seconds and led by 12 hits. See the [paired comparisons](../../benchmarks/results/v47-size.json).

## V51. Does Book catch up in two hours?

**Yes, on move loss.** At two hours Book led by 0.02461 nats (paired 95% interval 0.01428 to 0.03504). It matched a top recorded move on 70 more boards, though the interval for that difference included zero.

| Limit | Book positions | Blunder positions | Book loss ↓ | Blunder loss ↓ | Book hits | Blunder hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 min | 5M | 8M | 1.78248 | 1.76694 | 3,823 | 3,816 |
| 60 min | 9.5M | 16.5M | 1.72446 | 1.72687 | 4,016 | 3,990 |
| 90 min | 14M | 25M | 1.68746 | 1.69250 | 3,989 | 4,057 |
| 120 min | 19M | 33.5M | 1.66557 | 1.69018 | 4,099 | 4,029 |

Both time studies use optimizer time on one M4 Pro, seed 2701 and the same 8,192 development boards. Intervals resample boards 10,000 times and omit variation across runs. We chose the [two-hour comparison](../../benchmarks/results/v51-training-time.json) after seeing all of Blunder’s run and Book’s first 75 minutes.

At 30M positions Book solved 7,072 puzzles and Blunder solved 6,338. Book had finished its learning-rate decay. Blunder was still at full rate. The gap mixes the effects of size and training schedule.

## Recheck a checkpoint

Keep the weights beside their JSON record. The [evaluator](../../benchmarks/evaluation/family_eval.py) checks the inference policy, parameter count, training positions and weights digest. Two players can share weight shapes and read the board a different number of times.

```sh
python -m benchmarks.evaluation.family_eval --weights "$PLAYER" --puzzles "$PUZZLES" --out "$RESULTS"
```

For games add `--opponent "$OTHER" --openings "$BOOK" --pairs 64`. Here `$BOOK` is a JSON list of openings, each with a `uci` move array. Use a fresh output directory and keep weights, games and raw data outside Git.
