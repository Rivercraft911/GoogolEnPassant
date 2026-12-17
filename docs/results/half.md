# Can half a Pawn win?

**[At 2M](at-2m.md), both students still led our matched Pawn across 192 paired openings. Released Pawn is still far ahead.** The small models reuse the same four transformer blocks for two passes. Both fit below a strict limit of 471,028 trainable parameters. Reuse cuts the model size while still doing eight block evaluations. Speed and playing strength need their own tests.

```mermaid
flowchart LR
    A["64 squares"] --> B["Four blocks"]
    B --> C["Same four blocks again"]
    C --> D["Direct move scores"]
    C --> E["CompactReply • two board reads per move"]
    C --> F["Echo • exchange clues + four shared slots"]
    C --> G["SharedRead • two reads for the whole board"]
    E --> H["Adjust each legal move"]
    F --> H
    G --> H
    D --> I["Pick the highest score"]
    H --> I
```

The three paths are separate experiments. CompactReply keeps [Reply’s move scorer](../../src/gep/models/backbone.py) and reduces each feed-forward hidden layer from 192 to 172 channels. That saves 23,040 weights from the wide control. [Echo](../models/echo.md) uses a smaller value head and a second round of reading. Its two move queries exchange information. Four learned slots summarize the position. Neither player receives explicit opponent-reply labels or searches a game tree.

## Identical first 500,000 boards

All eight players used seed 701, the same board order, 489 updates and the same 10M schedule. Muon updated block matrices and AdamW handled the rest. The [primary comparison](../models/half-review.md) is CompactReply against legal Pawn on ordinary boards. This checkpoint came **before the end of warmup**. The full experiment uses a separate final split. We still need another seed for replication.

| Player | Parameters | Engine agreement | Full lines / 10,000 | Harder lines / 3,778 |
| --- | ---: | ---: | ---: | ---: |
| **CompactReply** | **469,851** | **38.22%** | **3,808** | **584** |
| Echo | 469,142 | 38.85% | 3,817 | 605 |
| Wide control | 492,891 | 37.84% | 3,552 | 519 |
| Compact | 531,258 | 38.28% | 3,507 | 558 |
| Reply | 906,363 | 38.86% | 4,102 | 632 |
| Workspace | 944,730 | 39.25% | 3,865 | 615 |
| Pawn, legal loss | 942,057 | 35.14% | 2,517 | 376 |
| Pawn, full loss | 942,057 | 34.71% | 2,537 | 365 |
| [Released Pawn](https://huggingface.co/d3xvn/pawn), 180M | 942,057 | — | 7,464 | 1,812 |

On 32,768 development boards, CompactReply gained 3,637 and lost 2,630 matches with a top engine move against legal Pawn. Echo gained 3,658 and lost 2,445. Ties at the top count. Full lines require every move in the public ChessBench solution, with alternative final mates accepted. The harder set covers all 1600+ rating bands where the released player scored below 70%. Our 95% goals require 9,500 full lines and 3,590 harder lines.

[Baseline results](../../benchmarks/results/v5-500k.json) and [new results](../../benchmarks/results/v6-500k.json) include score definitions and file hashes. Puzzle gains and losses compare with the released player. Development gains and losses compare with the matched legal control.

## Play both colors

Each match uses the same first 64 historical opening histories, ten half-moves apiece. Each player gets each color once. Both choose the best legal policy score greedily with queen-only promotions. The referee retains history and claims available draws immediately. All 768 games finished within 240 additional half-moves and passed independent PGN replay.

| Player | Opponent | Wins / draws / losses | Score | 95% interval |
| --- | --- | ---: | ---: | ---: |
| CompactReply | Pawn, legal | 54 / 65 / 9 | 67.58% | 62.11–72.66% |
| CompactReply | Pawn, full | 58 / 62 / 8 | 69.53% | 64.06–75.00% |
| CompactReply | Released | 1 / 12 / 115 | 5.47% | 2.73–8.20% |
| Echo | Pawn, legal | 62 / 55 / 11 | 69.92% | 64.45–75.39% |
| Echo | Pawn, full | 59 / 54 / 15 | 67.19% | 61.33–73.05% |
| Echo | Released | 0 / 17 / 111 | 6.64% | 3.52–10.16% |

One point per win, half per draw. Each interval resamples opening pairs 20,000 times and omits variation across training seeds. These historical positions may overlap training. Echo’s matches were added after viewing its development score. A match score on one book gives no official Elo rating.

## What happened at 1 million?

The two smaller players still led legal Pawn in games and puzzles, but the game scores narrowed. The [exploratory 1M check](../../benchmarks/results/v6-1m.json) uses the same seven continuing players at update 978. The wider control stopped at 500k. We reran 500k puzzles on CPU for CompactReply, Echo and legal Pawn and reproduced the previous full and harder totals.

| Player | Engine agreement | Full lines / 10,000 | Harder lines / 3,778 |
| --- | ---: | ---: | ---: |
| CompactReply | 41.46% | 4,665 | 730 |
| Echo | 42.03% | 4,620 | 763 |
| Pawn, legal | 39.84% | 3,451 | 538 |
| Pawn, full | 39.41% | 3,428 | 536 |
| Compact | 42.02% | 4,599 | 755 |
| Workspace | 42.60% | 4,781 | 778 |
| Reply | 42.60% | 4,532 | 754 |

On the same 64 opening pairs against the **1M legal Pawn**, CompactReply scored 39 wins, 69 draws and 20 losses for 57.42% (51.56–63.28%). Echo scored 42 wins, 71 draws and 15 losses for 60.55% (54.69–66.02%). Both intervals resample whole opening pairs. The estimated difference between the two students spans zero. The 256 new games passed replay and hash checks. The 1M players have yet to face the published 180M checkpoint.

## Which computations helped at 500k?

| Frozen intervention | Change in correct choices / 32,768 |
| --- | ---: |
| CompactReply with a single trunk pass | −1,457 |
| CompactReply without the move correction | −160 |
| CompactReply sharing the mean summaries across moves | −6 |
| Echo without slots | −18 |
| Echo with one read, no exchange and no slots | −10 |
| Echo without the move correction | −426 |
| Echo with a single trunk pass | −1,316 |

The second pass matters to both trained players. Sharing summaries barely changed accuracy. The [SharedRead experiment](../models/shared-read.md) learns two summaries directly. These frozen tests measure reliance at inference. Training from scratch is the test of whether a computation pays for itself.

## Reproduce the comparison

Use the [v5 training format](../training/scaling.md). Select one player per output directory. The stop marker keeps the original schedule and optimizer state. Remove `--through-shard 1` to resume through 10M.

```sh
gep-scale --arms compact-reply --data "$DATA" --out "$RUN" --batch 1024 \
    --seed 701 --warmup 500 --puzzles "$PUZZLES" --reference "$REFERENCE" --through-shard 1
python -m benchmarks.evaluation.half_score compact-reply --checkpoint "$RUN/compact-reply/model-500000.safetensors" \
    --pawn "$PAWN" --dev "$DATA/dev.npz" --puzzles "$PUZZLES" --reference "$REFERENCE" --out scores.json
python -m benchmarks.selfplay.half_arena --candidate "$RUN/compact-reply/model-500000.safetensors" \
    --pawn "$PAWN" --openings "$BOOK" --out match/summary.json --pgn match/games.pgn
python -m benchmarks.selfplay.verify_half_arena match --openings "$BOOK"
```

For Echo, replace the model name and add `--candidate-arch echo` to the arena command. For the wide control use `compact-reply-control`. Check [training progress](../training/learning-curve.md), the [fresh data reserve](../datasets/reserve.md), [outcome-only learning](outcome-pilot.md) and [predicting what a peer will see](../training/peer-future.md).

[Back to results](../README.md#results)
