# The sub-million chess challenge

**Long-term goal.** Reach grandmaster playing strength with fewer than 1,000,000 parameters. That requires a rating against a documented opponent pool at a stated time control. Puzzle performance alone cannot establish it.

**Immediate goal.** Beat released Pawn with at most 471,028 parameters and no tree search. Our local mark to beat is 7,464 full solutions. We also want to beat Pawn in games, playing both colors from the same openings.

## Who leads on puzzles?

These are our local results on the public 10,000-puzzle ChessBench file. Each solver gets the current board and picks a legal move without playing out successors. A solve requires every decision in the line. Hard includes 3,778 puzzles rated 1600 or higher. Expert is the subset of 1,855 rated 2000 or higher.

| Model | Parameters | Full solutions | Hard | Expert |
| --- | ---: | ---: | ---: | ---: |
| [L1-long](https://github.com/KilroyHere/chess-nn/blob/main/weights/README.md) | 981,889 | 8,085 | 2,225 | 774 |
| [ChessFormer-898K, distilled](https://huggingface.co/mehulrao2/chessformer/tree/131fb3157bbbcc0b532d07f31abefeff67c8132c/chessformer-898k) | 898,102 | 8,000 | 2,159 | 736 |
| [TinyPawn David](https://github.com/Xtardy/tinypawn/blob/main/docs/ARCHITECTURE.md) | 880,538 | 7,752 | 2,022 | 675 |
| [Pawn](https://github.com/d3xvn/pawn) | 942,057 | 7,464 | 1,812 | 569 |
| PassEcho pilot | 470,678 | 6,505.3 | 1,393 | 417.3 |
| Matched Echo control | 469,142 | 6,499 | 1,390 | 414.7 |

Both Echo rows average three training orders. Each used the same 10M parent, followed by 102,400 additional boards. The external checkpoints received substantially more training.

- [L1-long’s ledger](https://github.com/KilroyHere/chess-nn/blob/main/experiments/goal150/LEDGER.md#l1-long-finished-2026-12-12-0823-utc-183-h-127b-positions--5-passes) reports 80.79%. The model has 14 layers of width 80. It saw 254M positions five times. The training targets mixed 80% from a 4M teacher with 20% from Stockfish.
- [ChessFormer](https://github.com/mehulrao/chessformer) reports 78.9% after 180M boards and 80.05% after distilling a larger teacher on another 90M. It uses four blocks four times. Our local scores after passes one through four were 6,616, 7,652, 7,911 and 8,000. These are intermediate predictions from one trained network. Training four different networks could give different results.
- [David’s training](https://github.com/Xtardy/tinypawn/blob/main/docs/ARCHITECTURE.md) used 418M boards and a 6.2M teacher. Our result matches its published 77.52% float result. [Pawn](https://github.com/d3xvn/pawn) used 180M positions.

We used the public weights and local MLX policy inference in FP32. The local puzzle grader accepted alternative final mates and followed the project's queen-promotion convention. L1-long scored six more solves locally than reported, and ChessFormer scored five fewer. The precise causes are unresolved. Use the local scores when comparing checkpoints here. Full training data, exact compute and selection of checkpoints vary across projects. This is the strongest group we verified, with no claim of a world record.

## What we learned from the pilot

PassEcho keeps the four shared blocks and adds channel-specific adjustments before each attention and feed-forward operation on the second board pass. Its 1,536 additional parameters start at zero. At initialization the new player matched the parent exactly on the checked boards. Its advantage over the matched Echo averaged **6.3 overall and three hard puzzles**. Paired 95% intervals were −1.3 to +14 overall and −2 to +8 hard. The experiment gives us no reliable reason to switch. Both versions reversed zero of the 1,308 previously identified confident mistakes.

L1-long solved 521 lines ChessFormer missed. ChessFormer solved 436 that L1-long missed. All three PassEcho runs solved 166 lines missed by both. Those are evaluation examples only. The experiment shows that the players have complementary strengths.

## Deeper recurrence

The [reply pilot](move-edits.md) evaluated changed squares separately from recurrence. Keep the following experiment separate so we can tell which change helped.

Train a four-pass Echo from the start, with a move prediction after each pass. Compare against two passes at matched positions and again at matched compute. Train a second version on a larger teacher's full distribution over legal moves, preserving ordinary training targets when the teacher is uncertain. Include a control trained for the same number of updates without the teacher. This separates the benefit of more thinking time from more informative labels.

Use multiple independent pretraining seeds and keep a fresh set of costly mistakes for evaluation. Track throughput, complete lines, ordinary move agreement and color-swapped matches. The existing public panels have informed many decisions. A result there needs confirmation on unseen positions and actual games.

[Benchmark results](../../benchmarks/results/v23-references.json)

[Back to results](../README.md#results)
