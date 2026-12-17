# What can the three players learn when they all miss a fork?

The [V4 split](data.md) used 1,048,576 supervised positions and 262,144 peer positions from the same [Lichess analysis export](https://database.lichess.org/#evals). Stockfish scores candidate lines on boards people analyze. The three players inherited the same weights and could all miss the same reply. [V4 results](../../benchmarks/results/v4.md) show what happened when each learned from the other two.

## Who picks the positions? Who supplies the feedback?

- **Recorded games.** [Lichess PGNs](https://database.lichess.org/#standard_games) show the moves played and the result. A player can win on time after missing a fork. The game tells us little about alternatives nobody tried.
- **Recorded engine self-play.** [Leela Chess Zero training archives](https://github.com/LeelaChessZero/lczero-training/blob/master/README.md#data-preparation) let us study positions another engine reached. [Version 6](https://lczero.org/dev/wiki/training-data-format-versions/) stores the game result and [each move’s share of search visits](https://github.com/LeelaChessZero/lc0/blob/master/src/trainingdata/trainingdata.cc). If search tried a move on 70 of 100 visits, its training target is 0.70. The chance of winning could still be tiny.
- **Our own self-play.** The [outcome trials](../results/outcome-pilot.md) rewarded the final result. A later blunder can obscure the value of an earlier move. [AlphaZero](https://arxiv.org/pdf/1712.01815#page=3) used search to teach move choice and game results to teach outcome prediction.

## Proposed test

Does Leela’s search help more than peer agreement on identical boards? This is a proposal. The later [Echo 2 trials](../results/echo2.md) used L1-long as their teacher.

1. Decode one Leela run and map its moves into [our legal move order](data.md). This needs a new converter. Sample one eligible position per game. Reserve whole games grouped by opening for testing. Exclude test positions whose board families appear in any known training split.
2. Make two copies of each supervised player. Train one to match its two frozen peers’ average probabilities and the other to match Leela’s visit shares. Keep batches, loss, learning rate and update count identical.
3. Play both copies against the unchanged original from the same 100 reserved positions, swapping colors. Compare points per opening, giving half a point for a draw. The three players share too much history to count as independent replications.

[Back to datasets](../README.md#datasets)
