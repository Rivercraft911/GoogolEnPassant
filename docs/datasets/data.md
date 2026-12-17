# Prepare a small chess dataset

Start with a plain JSONL excerpt from the [Lichess evaluation export](https://database.lichess.org/#evals) and a separate text file of positions for peer learning. Give each peer position its own line with four or six FEN fields. Peer mode reads only FENs and writes no scores.

```sh
python -m gep.data.prepare supervised evals.jsonl train.npz --limit 4096
python -m gep.data.prepare peer positions.fen peers.npz --exclude train.npz
```

Use new output paths. The converter keeps eligible boards in input order and prints counts of accepted and skipped rows. It holds accepted rows and family keys in memory. Repeat `--exclude` for earlier splits, including any holdouts. Only `x` and `aux` are read from those archives.

## Read one row

- `fen` stores the original position. In `x`, the 64 squares start at a1. For Black, ranks reverse and colors swap. The mover always plays up the board.
- `aux` stores castling rights and the legal en passant file. Family matching ignores clocks and en passant. It merges file reflections only when castling rights are absent.
- The first `count` pairs in `m` give legal moves in python-chess order. Each pair holds origin and destination. Positions with promotions or over 80 choices are skipped. Peer positions need one legal move and supervised positions need two.
- Supervised `score` follows the same order. Choose the deepest search, breaking ties by variation count then node count. Require at least depth 18 and 250,000 nodes. Up to five variations supply mover probabilities. A forced win scores 1 regardless of mate distance. Missing labels and padding score −1.

## What v4 used

The original run shuffled a pinned export slice and trained on four shards of 262,144 positions each. Peer training used 262,144 separate positions. The run also excluded earlier raw draws, puzzle paths and symmetric endgame exercises. This converter cannot reconstruct those exclusions from saved boards alone. Related openings can recur across splits.

## Can we trust the training targets?

We reconstructed all 2,064,062 stored move scores from the source. Every one matched. A separate rules check replayed 1,697,787 legal moves from 60,785 positions, including every legal en passant opportunity. We found no encoding or move-order differences. The peer pool and the four ordinary shards contained 1,310,720 distinct families in total.

There is still an important limit. The source reported mate in one on 3,144 training boards. On 2,199 of them a slower or unverified win shared the top score. Picking the first maximum in move order would miss 1,132 of those immediate finishes. We kept the original labels for this run, gave tied maxima equal credit, and counted actual mates separately.

Only 419,623 of the supervised boards have multiple scored moves. Related openings can appear in different splits. Even perfect agreement with these targets would leave gaps in our knowledge of alternatives, repetition and time controls.

### Source snapshot

The Lichess evaluation export used ETag `"6b0fc34a-54046f32a"`. For v4 training, use complete lines in the next 144 MiB after the original 96 MiB prefix. NumPy seed 5404 permuted 2,038,968 new records. Each of four successive windows of 307,200 supplied 262,144 accepted examples. The next 270,500 candidates supplied the peer boards. We blocked all earlier sampled families including rejected positions. The calibration and test pools came from unused windows in the original prefix. Each was held out from all model training.

[How to train](../training/training.md) · [Better sources of feedback](next-data.md)

[Back to datasets](../README.md#datasets)
