# Can two board summaries serve every move?

[CompactReply](half-review.md) asks two questions about the board for every legal move. At 500,000 training positions, giving every move the same two average answers corrected 50 choices and spoiled 56 on 32,768 development boards. That experiment still computed all the original answers. The [SharedRead player](../../src/gep/models/shared_read.py) learns two board-wide queries directly.

## How it works

1. Run CompactReply’s four blocks twice. Each of the 64 squares now has a vector of 96 numbers.
2. Each learned query scores those squares. A softmax over squares supplies weights for an average of their 32-channel contents. This gives two summaries per board.
3. Each move keeps its own start and end features. The scorer combines those features with the shared summaries through a nonlinear layer and adjusts the direct move score. A linear correction alone would add the same shared term to every move, which would cancel in the policy softmax.

The two queries are the rows of a 2 × 96 matrix. The dot product of a fixed query with a linear projection of a square can use one vector directly. A constant bias across squares cancels. The diagnostic output broadcasts the two raw score vectors over the move dimension for compatibility. Those scores cannot distinguish which move the opponent is answering.

## What gets cheaper?

| For one board with 80 move slots | CompactReply | SharedRead |
| --- | ---: | ---: |
| Trainable parameters | 469,851 | 463,835 |
| Square scores computed for the read | 10,240 | 128 |
| Multiply-accumulates for key projection, scoring and weighted pooling | 1,048,576 | 16,384 |

The table excludes the shared content projection, board encoder, per-move features, nonlinear scorer and value head. They still run. At width 80 a synthetic CPU check measured 47.36 ms per 32 boards for CompactReply and 46.17 ms for SharedRead. At width 32 it measured 46.33 ms and 46.06 ms. These small differences were noisy. The check used MLX 0.32.5, compiled float32 policy inference, three warmups and medians of 16 alternating pairs, four calls per sample, with other workloads active. GPU training speed remains open.

## How to test it

Train from scratch with the same board order, 10M learning-rate schedule and seed as CompactReply. Compare development engine agreement, cross-entropy, full puzzle lines, paired games and positions per second. Repeat on another training seed before committing to a cheaper scorer. The initial direct policy and value match CompactReply at the same seed. The correction starts at zero, so the output weight must move before gradients can reach the two queries.

A synthetic CPU check used 21 rows, batch size four, Muon with BF16 transformer blocks, seed 701 and a two-step warmup. Resuming after three updates gave identical final losses, parameters and optimizer state to six uninterrupted updates under Python hash seeds 1, 2 and 13. This checks checkpoint consistency on one machine. The hash seeds all used the same model initialization.

## First measured prefix

A [64-update training check](../../benchmarks/training/prefix_trial.py) used the same first 65,536 positions, seed 701, 1,024 batch size and full schedule as CompactReply. SharedRead matched the engine on 8,630 of 32,768 boards and CompactReply on 8,622. This is a warmup checkpoint with only eight hits separating the two.

For a [symmetry check](../../benchmarks/evaluation/mirror_probe.py), take the first 2,048 development boards without castling rights. Reflect the files and legal moves, including the en passant file. Reuse the original labels by chess symmetry. SharedRead got both views right 421 times to CompactReply’s 420. Just three outcomes differed, with two gains and one loss. Both policies chose the same move after reflection on 1,472 boards. No clear advantage yet. See [the test summary](../../benchmarks/results/v6-probes.json).

[Back to models](../README.md#models)
