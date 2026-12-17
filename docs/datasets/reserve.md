# A second set of ten million boards

**The SSD holds 200M training rows.** The [verified V7 pool](../../benchmarks/results/early-studies.json) added 180M to the two earlier sets below. The [seven-player comparison](../results/at-2m.md) used the original 10M set. The V6 reserve added a separate 10M plus development and blind splits of 32,768 each.

| Training positions only | Original | Reserve |
| --- | ---: | ---: |
| Positions | 10,000,000 | 10,000,000 |
| Engine-scored moves | 19,881,874 | 20,524,991 |
| Boards with multiple scored moves | 4,077,937 | 4,295,179 |
| 2–7 pieces | 989,304 | 695,046 |
| 8–16 pieces | 1,971,816 | 1,988,404 |
| 17–24 pieces | 2,720,429 | 3,065,623 |
| 25–32 pieces | 4,318,451 | 4,250,927 |

The reserve has more boards with several scored moves and fewer sparse endgames. These differences matter when comparing fresh data with a second pass over the original boards.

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

[Pawn’s training run](https://github.com/d3xvn/pawn/blob/main/results/train_180m.jsonl#L88) used 175,781 batches of 1,024 samples. That counts visits. Our 180M counts distinct board families under the original rules.

V7 continued the same Lichess export and checked 27,747,965 earlier families. Verification replayed all 180M rows, rechecked all 360 files and found no overlap with those families. Of the new positions, 73,250,817 have more than one scored move.

| SSD folder | Contents | Training files |
| --- | --- | ---: |
| `work/v7/ready/180m` | V7 only | 360 |
| `work/v7/ready/200m` | V7 plus the original and reserve sets | 400 |

**The 200M folder includes the entire 180M folder.** Both use the V6 development and blind sets. The later [V44 audit](quality.md#v44-check-the-existing-200m) ignored castling rights and merged more symmetries. It found 211 V6 blind placements in Blunder’s 61M training pool. Use a fresh holdout when evaluating that player.

The [assembly tool](../../benchmarks/data/data_pool.py) links verified archives on the same volume. Treat the shared files as read-only. For a separate build, set `WORK` to the SSD work folder and choose an unused destination.

```sh
python -m benchmarks.data.data_pool "$WORK" "$WORK/v7/ready-copy"
```

[Released Pawn’s model card](https://huggingface.co/d3xvn/pawn#training) reports a small decline after further training at a lower learning rate. The [Echo release](../results/v27-scale.md) used up to 61M positions per player.

[Back to datasets](../README.md#datasets)
