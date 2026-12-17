# Two million positions

**At 2M, Echo scored 56.64% against our matched Pawn and 14.84% against released Pawn.** It solved 658 more full puzzle lines than matched Pawn with 49.8% as many parameters. CompactReply and Echo split their direct match almost evenly. Workspace led this group on puzzles.

From 1M to 2M, matched Pawn gained 1,016 solves. Echo gained 505 and CompactReply gained 382. Their leads fell from 1,169 and 1,214 puzzles to 658 and 580. See [3M](at-3m.md) and [5M](at-5m.md) for the later checkpoints.

## Same data, same schedule

All seven players saw the same four shuffled shards, seed 701, 1,956 updates, batch 1,024, Muon plus AdamW, bfloat16 and a 500-step warmup on a 10M schedule. Engine agreement counts ties for the top evaluation on 32,768 ordinary development boards. The original comparison was [CompactReply against legal Pawn](../models/half-review.md). This check used development data only for engine agreement.

| Player | Weights | Agreement | Full puzzles / 10,000 | Harder / 3,778 |
| --- | ---: | ---: | ---: | ---: |
| Echo | 469,142 | 44.47% | 5,125 | 860 |
| CompactReply | 469,851 | 44.08% | 5,047 | 862 |
| Compact | 531,258 | 44.55% | 4,929 | 811 |
| Reply | 906,363 | **44.82%** | 5,184 | 908 |
| Workspace | 944,730 | 44.72% | **5,278** | **932** |
| Pawn, legal loss | 942,057 | 43.09% | 4,467 | 725 |
| Pawn, full loss | 942,057 | 42.46% | 4,391 | 702 |
| [Released Pawn](https://huggingface.co/d3xvn/pawn), 180M | 942,057 | — | 7,464 | 1,812 |

Full solutions require every solver move on the public ChessBench lines, accepting alternative final mates. Harder means every 1600+ puzzle in the rating bands where released Pawn scored below 70%. A 95% score takes 3,590 solves there. Echo solved 212 that released Pawn missed in these bands and missed 1,164 it solved. The two small models differ by only two hard solves, yet 532 hard puzzles split them. These puzzles were for evaluation only.

Echo gained 2,887 top moves and lost 2,435 relative to matched legal Pawn. Its biggest advantage was on boards with 17–24 pieces (+2.36 percentage points). With seven pieces or fewer the advantage was just 14 hits in 3,670 positions.

## Play both colors

| Player vs matched legal Pawn | First 64 pairs | Additional 128 pairs | Wins / draws / losses | Pooled score | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Echo | 51.17% | 59.38% | 123 / 189 / 72 | 56.64% | 53.13–60.16% |
| CompactReply | 58.20% | 53.71% | 102 / 220 / 62 | 55.21% | 52.21–58.20% |
| Workspace | 63.28% | 61.33% | 137 / 202 / 45 | 61.98% | 58.85–65.10% |

The smaller players traded places across the two sets. Their paired difference against Pawn was +1.43 points in Echo’s favor (−2.99 to +5.99). In 256 games against each other on the second set, Echo scored 50.98% (46.68–55.27%). Workspace scored 49.61% against Echo (45.51–53.71%). These results leave the head-to-head ranking uncertain.

On the first set, Echo and CompactReply scored 56.25% and 54.69% against the matched full-loss Pawn. Against **released Pawn** they scored only **14.84% and 10.55%**. That opponent has had 90 times as many training positions.

All 2,176 main games finished and passed independent replay, including checks of opening order, results and file digests. Both opening sets come from an earlier quiet-opening experiment. Each side plays each color from ten half-moves of recorded history. All 192 endpoints are distinct and outside the first 2M training families. The sets share early moves. Use fresh openings for confirmation. Players choose the highest legal score, promote to queens and claim draws immediately. The cap is 240 further half-moves. Draws count half. The pooled intervals resample 192 whole opening pairs 20,000 times with seed 9396148. They exclude training-seed variation and model selection.

## What does the extra computation buy?

| Frozen change | Change in top moves / 32,768 |
| --- | ---: |
| Echo, only one pass through four board blocks | −2,647 |
| Echo, remove the move correction | −355 |
| Echo, remove the four scratch slots | −4 |
| Echo, one read per move with no exchange or slots | +6 |
| CompactReply, only one pass through four board blocks | −2,644 |
| CompactReply, remove the move correction | −157 |
| CompactReply, share the move summaries | −16 |

**Keep the second pass through the four shared board blocks.** The extra read inside Echo’s move scorer is a separate question. With one read, top choices stayed close and policy cross-entropy rose from 1.88139 to 1.88275. It solved 5,102 full lines (−23) and 864 harder lines (+4). In 384 additional replay-verified games on the same openings it scored 58.07% against legal Pawn. The paired difference of +1.43 points spans −2.47 to +5.21, so this gives no clear winner. These tests changed inference on frozen weights. The [10M check](../../benchmarks/results/early-studies.json) found that removing Echo’s second board pass cost 1,832 solves.

## Before 180M

The [180M pool](../datasets/reserve.md) passed verification. The later [V27 release](v27-scale.md) trained Blunder on 61M positions. This 2M result gives no direct comparison at 180M.

- [Outcome-only training](outcome-pilot.md) against multiple opponents earned just half a point more in 256 games. Both updates hurt ordinary move agreement.
- Of 2M reserve rows, 172,093 supported the same two legal replies after either candidate move. The stricter subset had 134,709 roots with disjoint branch states. These are potential teaching examples.
- On 18,485 [Kovax](https://huggingface.co/datasets/NightWinkle/lc0-kovax-distill/tree/9bb6a10f5863559d892ea9771dfb3a609b34dd88) self-play positions, BT4-it332 had lower loss against recorded search probabilities than an equal blend with BT4-tf13tune (1.1679 vs 1.1717). These castling-free Chess960 samples leave transfer to standard chess open.

## Reproduce

See the [aggregate measurements and hashes](../../benchmarks/results/v8-2m.json) and [earlier checkpoints](half.md). Use the original 20-shard schedule and stop after four shards. This example repeats the comparison with seed 702. The table above used 701. Use separate, empty output directories.

```sh
gep-scale --data "$DATA" --out "$RUN702" --arms pawn compact-reply echo \
    --batch 1024 --seed 702 --warmup 500 --shards 20 --through-shard 4 \
    --puzzles "$PUZZLES" --reference "$REFERENCE"
python -m benchmarks.selfplay.half_arena --candidate-arch echo --candidate "$RUN702/echo/model-2000000.safetensors" \
    --opponent compact-reply --opponent-weights "$RUN702/compact-reply/model-2000000.safetensors" \
    --openings "$BOOK" --pairs 128 --out match/summary.json --pgn match/games.pgn
python -m benchmarks.selfplay.verify_half_arena match --openings "$BOOK" \
    --candidate "$RUN702/echo/model-2000000.safetensors" \
    --opponent-weights "$RUN702/compact-reply/model-2000000.safetensors"
```

[Back to results](../README.md#results)
