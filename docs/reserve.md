# A second set of ten million boards

The SSD now holds 20 million training boards in two distinct sets. The original 10M set stays fixed for the seven-player experiment. This reserve is for follow-up work. It has separate development and blind splits of 32,768 boards each.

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

The [manifest](../benchmarks/v6-data.json) contains the exact hashes, split sizes, cutoffs and aggregate counts. The generator, audit scripts, source ranges and reproduction instructions stay with the archives on the SSD. To recheck the 20 training files and regenerate the profile, use the following command with the data folder mounted.

```sh
python benchmarks/profile_pool.py "$RESERVE" --manifest benchmarks/v6-data.json
```

These are engine labels from submitted positions. The [outcome experiment](outcome-pilot.md) studies how the players can learn from each other without a new engine target.
