# A second set of ten million boards

The first two verified sets contain 20 million training boards. The original 10M set stays fixed for the seven-player experiment. The second 10M set is reserved for follow-up work. It has separate development and blind splits of 32,768 boards each.

| Training positions only | Original | Reserve |
| --- | ---: | ---: |
| Positions | 10,000,000 | 10,000,000 |
| Engine-scored moves | 19,881,874 | 20,524,991 |
| Boards with multiple scored moves | 4,077,937 | 4,295,179 |
| 2–7 pieces | 989,304 | 695,046 |
| 8–16 pieces | 1,971,816 | 1,988,404 |
| 17–24 pieces | 2,720,429 | 3,065,623 |
| 25–32 pieces | 4,318,451 | 4,250,927 |

The reserve has more comparisons between moves and fewer sparse endgames. If we compare fresh data to a second pass over the original boards, we should also break out results by piece count. A larger dataset alone cannot establish a stronger player.

## How the checks worked

1. Continue the same [Lichess evaluation export](https://database.lichess.org/lichess_db_eval.jsonl.zst) after the previous 17,630,239 complete records. Shuffle within windows of 65,536 using seed 5406 and the starting line. Retain distinct eligible positions in order. Each board needs 2–80 legal moves, no immediate promotion, sufficient material and an analysis of depth 18 or higher with at least 250,000 nodes. The existing rook exercise exclusions still apply.
2. Exclude 17,682,429 earlier board families including the protected games, evaluations, puzzles and peer data. A family looks from the mover’s side, keeps castling rights, ignores clocks and en passant, and merges file reflections when no castling rights remain. A further check protects 9,966 endgame exercise families under board symmetries.
3. Independently replay the selected records from the raw evaluations. Check legal move encoding, score direction and source order, then verify archive hashes and family separation across all 22 files. All 10,065,536 records passed. No family matched the protected index or another split. Related games and similar openings can still occur.

The [manifest](../../benchmarks/results/v6-data.json) contains the exact hashes, split sizes, cutoffs and aggregate counts. The generator, audit scripts, source ranges and reproduction instructions stay with the archives on the SSD. To recheck the 20 training files and regenerate the profile, use the following command with the data folder mounted.

```sh
python -m benchmarks.data.profile_pool "$RESERVE" --manifest benchmarks/results/v6-data.json
```

These are engine labels from submitted positions. The [outcome experiment](../results/outcome-pilot.md) studies how the players can learn from each other without a new engine target.

## Scaling toward 200 million distinct boards

[Pawn’s training run](https://github.com/d3xvn/pawn/blob/main/results/train_180m.jsonl#L88) used 175,781 batches of 1,024 samples. That measures training visits. Our target counts distinct board families under the rules above. The two quantities describe different aspects of the experiment.

The v7 data job continues the pinned Lichess export at the exact next shuffled record. It checks against 27,747,965 protected families. The target is 360 additional files of 500,000 boards. An early check of the first 20 files passed legal move replay, score reconstruction, source ordering and cross-file family checks. Those 10 million positions had 20,857,103 move scores. Full publication requires the final source reconstruction, exact duplicate check across all 360 files and archive checksums.

The [assembly tool](../../benchmarks/data/data_pool.py) reads the verification reports and creates two training directories together, using hard links on the same volume. The 180M view contains only the new v7 boards. The 200M view adds the original 10M and the 10M reserve. The views overlap and must never be added together. Each uses the separate v6 development and blind sets. The seven-player experiment continues to use the original 10M.

For a verified build, the following command creates a new destination once. The SSD worker already queues this step. Treat the shared archives as read-only. Use 360 or 400 shards respectively for a new run.

```sh
python -m benchmarks.data.data_pool "$WORK" "$WORK/v7/ready"
```

A fair next comparison trains each player on the same fresh 180M boards, with matched order and a learning-rate schedule covering the entire run. The [released model card](https://huggingface.co/d3xvn/pawn#training) reports a small decline after a separate, lower-rate continuation. More positions alone offer no guarantee of better play.

[Back to datasets](../README.md#datasets)
