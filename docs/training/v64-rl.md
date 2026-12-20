# Does playing new games after an update help Book?

This is an exploratory CPU experiment. The [previous Blunder update](../results/rev2-returns.md) tied its shuffled-outcome control after 533,214 sampled turns. This time the question is whether refreshing the player that generates games improves the next update. This document fixes the comparison before measuring the pilot.

## Players and games

Start every fit from the same 982,214-parameter two-pass Book, seed 6221, after 10M supervised visits. Keep one search-free forward call for every decision. The frozen training opponents are that Book and 10M Blunder seed 6211, in equal shares. Both opponents take the highest-scoring legal move. Hold out 10M Book seed 6222 and L1-long from self-play. L1-long supplied supervised targets before this experiment.

Draw ten-ply prefixes from frozen Book at temperature 1.25. Reject terminal or duplicate starts, and cap each four-ply family at eight starts. Exclude the four-ply families and starting placements in the V61 development book and the V63 screen and final development books. All comparisons are developmental. Never use a sealed book, puzzle or endgame panel here. Save full histories and placements for a later overlap audit.

Each opening gets both colors against the same rival. The learner samples at temperature 0.65. Start each arm with the same prefix schedule and streams of random quantiles. Play to completion, claiming available draws. Use queen promotions and cap games at 320 plies after the opening. Keep unfinished games in the record, with zero training weight. Replay every game, verifying the seats, moves and result. Verify the sampled probabilities before updating. Ignore forced choices, prefixes and opponent turns in the policy loss.

## Four rounds, four players

| Player | Generator at start of each round | Result credited to each learner move |
| --- | --- | --- |
| Online | Current online player | Own terminal points |
| Stale | Frozen parent | Own terminal points |
| Online shuffled | Current online shuffled player | Another game's terminal points |
| Stale shuffled | Frozen parent | Another game's terminal points |

Shuffle whole-game results within round, learner color and opponent. Do not shuffle turns independently. The stale pair reuses the same games. All four players share round-one games. The online players each play their own games after updating. Identical seeds for the same first update must produce identical parameters within each real or shuffled pair.

Subtract the frozen parent's predicted score before the move, with no discount. Use the probability of the sampled action under the actual generator in the clipped likelihood ratio (0.8 to 1.2). Regularize with forward KL from the original parent at temperature one, weight one. Anchor every arm to the same parent. Use FP32 Adam, learning rate 0.000005 and batch 32. Reset its moments at each round boundary. Uniformly subsample eligible turns without replacement within each opponent and color to the same fixed quota in every arm. Use one pass per round. Record realized KL and changed greedy choices on shared first-round boards after each update. Treat an arm exceeding 0.1 nats there as a failed stability check. Report imbalance in drift even when below that limit.

## Pilot and stop rules

Time 64 full games and one short update before expanding. Use separate pilot openings. Record completion, outcome diversity, eligible moves, probability reconstruction and update throughput. Stop if fewer than 90% finish, fewer than two results occur, replay fails, or a nonfinite value appears. Aim for 1,024 games per round per player and 24 retained turns per game on average. Decrease the quota to 16 or 8 if the pilot has few eligible turns per color and opponent. Allow a margin for variation. If a stratum later falls short, stop without changing the schedule. Choose the largest power of two from 128 to 1,024 games per round consistent with a six-hour CPU budget, reserving time for evaluation. Record that choice before the first full fit. A throughput pilot cannot establish playing strength.

## Readout

Use greedy color-swapped games from all 320 familiar development starts (V61 dev, V63 screen and V63 final) against the frozen parent, held-out Book and L1-long. The parent also plays the held-out opponents. Group by the placement after four plies and resample whole groups 20,000 times. Average the two held-out opponents equally within a start. Report scores and paired differences, counting unfinished games against the player under test in the lower bound. Also show separate scores by opponent. The interval describes these fitted players.

The main contrasts are online minus stale and online minus online shuffled on held-out opponents. Also report stale minus stale shuffled and the difference between those two real-minus-shuffled gains. Require positive paired lower 95% bounds for both main contrasts and improvement over unchanged Book on holdouts before considering an exploiter. Require at least 55% against the parent with a lower 95% bound above 50%. Report complete solutions on the 10,000 public puzzles and conversions and saves on the 512 V60 extra development starts. Flag losses beyond one percentage point on puzzles or two points on either endgame metric. Overlapping uncertainty needs confirmation. A successful screen still needs a fresh independent seed and new evaluation before promotion.

All large files, checkpoints and temporary files stay in `work/v64/rl` on the external SSD. Use the CPU and low process priority. Check `work/v63/control/STOP` and `work/v64/STOP` throughout. Do not start a cloud job or use the Metal trainer.
