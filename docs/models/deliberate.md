# Eight blank slots before a move

**Hypothesis.** A second read of the board might help a small policy combine distant clues. Sharing the work across all moves could keep that second read cheap enough to train on more positions. Measure both playing strength and examples per second to find out.

[`DeliberateModel`](../../src/gep/models/deliberate.py) uses the [David backbone](architecture.md) with its existing visibility maps. It has 944,730 parameters, including 64,192 for the workspace.

1. Start every position with the same eight learned vectors of 64 numbers. None has an assigned square or chess task.
2. Each vector attends to the 64 square features and all eight vectors, then updates itself. Repeat once with the same weights. The second read can depend on what the other slots learned in the first.
3. Each slot produces two maps of the board. For a move from e2 to e4, multiply its source map at e2 by its destination map at e4. Sum over slots, divide by √8 and add to the ordinary move score. Keep only legal moves.

The eight outer products give a correction of rank at most eight. The network computes this matrix once per board. It constructs no successor positions. Training uses the ordinary policy and value losses, with no tactical labels. The third output gives the row and column of the score matrix for each move, useful for inspection.

## A smaller version

[CompactModel](../../src/gep/models/deliberate.py) has **531,258 parameters**. It runs blocks 1, 2, 3 and 4 in sequence, then sends the updated square tokens through those same blocks again. Both passes train the same weights. It keeps the eight-slot workspace. This gives two separate kinds of repetition, first in the square features and then inside the workspace.

## What to compare

Load the same weights into `DeliberateModel(rounds=2)`, `rounds=1` and `rounds=0`. Compile each separately. One round removes the reread. Zero bypasses the workspace. All three keep the same value estimate. These comparisons test how much a trained player relies on each step. A separate training run with a matched compute budget is needed to judge whether the extra work was worthwhile.

The idea draws on [pause tokens](https://arxiv.org/abs/2310.02226), [Perceiver’s latent bottleneck](https://arxiv.org/abs/2103.03206) and [Universal Transformer recurrence](https://arxiv.org/abs/1807.03819). Those papers motivate the design. Its effect on chess strength remains an empirical question.

## Optional experiment · What would change after this move?

The [prototype loss](../../benchmarks/training/latent_probe.py) has only been checked on synthetic inputs. Take two legal moves from one training position. For each resulting board, a frozen copy of the player averages the origin and destination features of likely replies, weighted by its own policy. A temporary linear decoder tries to predict the difference between those averages from the original board’s move scores. Comparing two moves from the same board may help isolate their consequences.

Only the workspace and decoder learn. A KL penalty discourages changes to the original move probabilities. Discard the decoder for play. The experiment borrows future feature prediction from [Schwarzer et al.](https://arxiv.org/abs/2007.05929) and the focus on policy-relevant predictions from [MuZero](https://arxiv.org/abs/1911.08265). The player still makes one forward pass without search.

Compare against the untouched checkpoint and an equal-budget run that randomly swaps the child targets within each pair. Require better paired game results without worse general move accuracy. Reject the hypothesis if only the decoder improves. It could exploit move coordinates or scores for illegal moves. The frozen teacher can also repeat its own errors.

[Back to models](../README.md#models)
