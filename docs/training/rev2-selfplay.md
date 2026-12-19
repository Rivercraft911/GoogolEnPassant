# A small self-play test before a larger budget

The [first result](../results/rev2-selfplay.md) gives us a reason to test better use of the moves already played. A game between two proposed moves yields one training pair. A full game can also supply many decisions by the current player. The player gets a different board at each move, even when the final score stays the same.

## Reproduce the split comparison

Use the [disagreement study](rev2-question.md) through the pack step, including its original outcome files and replay receipts. Each of 20,000 bootstrap samples draws whole games with replacement within the two groups, using seed 624021. Compare all six choices of two out of four repeats against the other two on every retained board.

```sh
"$P" -B -m benchmarks.reporting.rev2_repeatability --work "$W"
```

## Check a baseline without updating the player

Use the retained decisions from that study. Keep both proposals and both rivals. Fix the first draw seed, 624012. At offsets of 2, 10 and 30 half-moves after the decision board, reconstruct the position **before** the student draws a move. Skip finished games and forced choices. This avoids selecting a move because it happened to decide the outcome. The initial forced choice contributes no policy update. Keep the full score from the student's point of view.

For each remaining decision compare two estimates of the expected result before the move, a constant 0.5 or the frozen player's own value. Measure the squared prediction error on final scores of 1, 0.5 or 0. For policy learning, also weight the squared error by the squared length of the vector `one_hot(move) − probabilities` under the original temperature of 0.65. This gives the squared length of a policy gradient with respect to temperature-scaled move logits for a terminal reward minus a fixed baseline. The change in this second moment is the main diagnostic. It cannot establish the variance of parameter updates or playing strength.

Pool eligible turns and report each offset separately. The number of turns per game varies. Resample the original games by material group, preserving every branch and turn. This is a retrospective diagnostic on a filtered set of games. Do no fitting in this check.

Reproduce the [measured baseline comparison](../results/rev2-selfplay.md#does-the-value-head-help) using all the original inputs above. The runner draws 20,000 bootstrap samples using seed 624022. It reconstructs the random sample for every chosen action, recording changed choices and rejecting a draw outside its action interval by more than 0.00001.

```sh
"$P" -B -m benchmarks.reporting.rev2_advantage --work "$W"
```

## Proposed first learning experiment

* Start after [pretraining and confirmation](rev2-scaling.md#proposed-decision-order). Freeze the successful Book as the parent and retain the finished 10M Books as opponents. Collect a small batch of fresh games, for example 4,096 games in balanced color pairs. Have the student sample its own moves and face a frozen copy and older checkpoints. Keep complete histories and hold out opening families, opponents, puzzles and endgames for evaluation. Start with full games without forced teacher moves. Keep the pretraining evaluation openings separate.
* Save the legal move list, selected move, sampling probability, predicted result and final game outcome. Replay every game before learning. Give zero learning weight to forced moves, to the opponent's turns and to unfinished games. Report how many this removes. A new student needs fresh games from its own policy.
* Compare one small policy update using the final result minus the pre-move baseline with a matched control that breaks the link between the result and the moves. Shuffle results by game within opponent and color. Match inputs, update count and drift from the parent. Include an unchanged parent. Keep the same two-pass forward call at evaluation. A trial that only improves against its own training opponents has yet to show transfer.
* Before scaling reinforcement learning, require a score of at least 55% against the parent, a paired 95% lower bound above 50%, an advantage over the shuffled control, and [tactical and endgame checks](rev2-confirmation.md) within the existing margins. Repeat from a second seed with fresh games. Compare to L1-long and a held-out rival. Measure elapsed time and cost per accepted training move separately from the cost of optimization.

The 4,096-game example sets a starting size for a future pilot. No GPU time or larger self-play run is committed by this plan.
