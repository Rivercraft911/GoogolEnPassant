# CompactReply experiment design

This was the initial test plan. The [10M comparison](../results/echo-survival.md#how-the-10m-run-ended) recorded 6,191 solves for CompactReply and 6,173 for local legal-move Pawn.

Start with [CompactReply](../../src/gep/models/compact_reply.py). It spends 469,851 weights on four blocks used twice and a move scorer. That leaves 1,177 whole weights under half of Pawn’s 942,057. Shrinking each block’s hidden layer from 192 to 172 removes 23,040 weights from the 492,891 control. Keep that control to measure the price of shrinking.

## What counts as a win?

At [500,000 boards](../../benchmarks/results/v5-500k.json), Reply solved 237 more puzzles than Workspace but matched the engine on 129 fewer development boards. Both were still warming up. Compact beat legal-move Pawn by 1,026 matches on 32,768 boards, yet it used 531,258 weights and a different scorer. None of these results measures CompactReply.

Choose engine agreement against legal-move Pawn at 10 million boards as the primary test. Match board order, training schedule and loss. For each seed, count boards gained and lost against Pawn. Repeat the comparison with a second seed before calling a lead reliable. Report puzzle solves and elapsed training time separately. Reusing weights saves space while still running eight blocks per board.

## Does each move need its own read?

The [scorer](../../src/gep/models/backbone.py) sees both the move itself and two summaries of the board. Disabling the whole correction removes both routes. A cheaper test can isolate what changes when moves share information.

1. Freeze the trained player. On development boards, average the first summaries across legal moves, then separately average the second summaries. Ignore padding.
2. Give every move those same two averages. Keep each move’s own query and all scoring weights intact.
3. Count corrected and spoiled choices. Check policy cross-entropy too. A rise means the predicted probabilities fit the training targets less well on these boards.

If sharing holds up, train a version that reads the board once with two learned queries shared across moves. Measure its speed. A drop in the frozen test suggests reliance on move-specific information. It cannot establish that the model predicts an opponent’s reply.

Separately, train the same 172-wide player with one pass. Compare at equal boards and equal time to see whether a second pass earns its cost.

[Back to models](../README.md#models)
