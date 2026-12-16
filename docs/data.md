# Prepare a small chess dataset

Start with a plain JSONL excerpt from the [Lichess evaluation export](https://database.lichess.org/#evals) and a separate text file of positions for peer learning. Give each peer position its own line with four or six FEN fields. Peer mode reads only FENs and writes no scores.

```sh
python -m gep.data supervised evals.jsonl train.npz --limit 4096
python -m gep.data peer positions.fen peers.npz --exclude train.npz
```

Use new output paths. The converter keeps eligible boards in input order and prints counts of accepted and skipped rows. It holds accepted rows and family keys in memory. Repeat `--exclude` for earlier splits, including any holdouts. Only `x` and `aux` are read from those archives.

## Read one row

- `fen` stores the original position. In `x`, the 64 squares start at a1. For Black, ranks reverse and colors swap. The mover always plays up the board.
- `aux` stores castling rights and the legal en passant file. Family matching ignores clocks and en passant. It merges file reflections only when castling rights are absent.
- The first `count` pairs in `m` give legal moves in python-chess order. Each pair holds origin and destination. Positions with promotions or over 80 choices are skipped. Peer positions need one legal move and supervised positions need two.
- Supervised `score` follows the same order. Choose the deepest search, breaking ties by variation count then node count. Require at least depth 18 and 250,000 nodes. Up to five variations supply mover probabilities. A forced win scores 1 regardless of mate distance. Missing labels and padding score −1.

## What v4 used

The original run shuffled a pinned export slice and trained on four shards of 262,144 positions each. Peer training used 262,144 separate positions. The run also excluded earlier raw draws, puzzle paths and symmetric endgame exercises. This converter cannot reconstruct those exclusions from saved boards alone. Related openings can recur across splits.
