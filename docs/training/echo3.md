# V60. Can Echo learn to finish a game?

The moonshot is grandmaster strength with a single network call, fewer than a million parameters and no search at play. Blunder is the small test bed. Book is the sub-million contender. Holy Hell is a separate larger player and potential teacher.

## First local trial

Start all three students from release Blunder (469,142 weights, 61M boards). Each adds 1,558 weights. A 16-number vector follows each legal move through two passes over the same board. It reads the endpoints, promotion type, halfmove clock and number of previous occurrences of the current position. The network never plays a successor. Three logits per move estimate loss, draw and win. Add the win logit minus the loss logit to the move score. Underpromotions start six logits below the queen sharing their endpoints.

Use the 192 historical V14 opening families and seed 6001. Reserve 64 for paired games against frozen Book. Play two independent continuations of each remaining opening with the initial policy at temperature 0.85 throughout. The referee claims available draws. Discard unfinished games after 320 half-moves beyond the opening. Hold out 24 self-play opening families and exclude development placements shared with training under reflection or color reversal.

Train the whole network for one visit to every post-opening decision, including the last. Use Adam at 0.00003, global gradient clipping at 1, batches of 128 including the tail and FP32. Minimize played-move outcome cross-entropy, plus half the binary cross-entropy of the board value against realized points, plus forward KL from the frozen starting policy. Only the move played receives an outcome target. This measures results under the sampling policy, with noise from later moves and replies.

- **Recurrent** carries each move's state from pass one to pass two.
- **Reset** uses only the last pass for the move state. Both board passes remain.
- **Shuffled** keeps recurrence and permutes White's results across whole training games before restoring the mover perspective.

Match initialization and batch order across arms. The primary diagnostic is held-out outcome cross-entropy on played moves. Report whole-game averages, late decisions and policy drift. Compare the three students and unchanged Blunder on both colors against Book. Also play out 128 four-piece endings against seeded tablebase replies, with 32 starts in each material and result group from V46. Count wins converted, draws saved and unfinished games separately.

This pilot checks the learning signal and the complete pipeline. It cannot select a release. A larger run needs better outcome prediction than shuffled labels, evidence for carrying state over resetting it, and replication in games with new seeds and openings. Keep the public puzzle answers, the test games and the tablebase replies out of the updates.
