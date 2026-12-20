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

## Timing clarification before any full fit

The cold pilot compiled 57 CPU shared libraries in the temporary directory. Scaling this one-time overhead linearly per 1,024 examples would count compilation hundreds of times. Repeat the identical 32 steps once from the parent, verify that the training metrics and policy drift reproduce, and project using the repeat's measured training time plus the cold trial once. Keep the cold and repeated results. Do not change the quota, stability rule, opponents or evaluation based on either result.

The grader supplied 2,024 opaque four-ply placement hashes. An initial timing check had already generated 64 games. Discard that entire prefix set and its games before fitting anything. Regenerate all prefixes and the pilot against the expanded deny list. The new 2,080 starts belong to 674 four-ply families and share none of the excluded families. Keep a SHA-256 hash of every learned placement in order for each round and arm.

## Frozen training budget

The [64-game pilot](../../benchmarks/results/v64-rl-pilot.json) finished every game in 5,399 half-moves. Generation took 12.00 seconds. Replay recovered all 2,690 learner actions, including 84 forced choices. There were 9 wins, 18 draws and 37 losses for the sampling player against greedy rivals. The same 32 update steps took 31.73 seconds cold and 6.00 seconds warm. The repeated losses, selection order, KL and changed move count agreed exactly.

Use **1,024 games per round and 24,576 moves per update pass**. Each fit sees four passes on four separate batches for 4,096 games, 98,304 sampled decisions and 3,072 optimizer steps. The ten distinct game batches require 10,240 actual games across the four arms. The point estimate with CPU contingency and 100 minutes reserved for evaluation is 3 hours 38 minutes. This measures one machine under concurrent load.

Run from the checkout with the external work directory mounted. Each command is local. The prefix generator reads only the three development books and the grader's opaque family deny list. Run the cold pilot and its repeat before fixing the schedule. The training script refuses a changed contract.

```sh
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD/../work/v64/rl/tmp"
mkdir -p "$TMPDIR"
P=../work/.venv/bin/python
nice -n 17 "$P" -B -m benchmarks.data.v64_rl
nice -n 17 "$P" -B -m benchmarks.training.v64_rl
nice -n 17 "$P" -B -m benchmarks.training.v64_rl --repeat
nice -n 17 "$P" -B -m benchmarks.training.v64_rl_run
```

## Reproduce the development screen

The parent can run while training. The other four players require complete fourth-round records. The [grader](../../benchmarks/evaluation/v64_rl.py) reuses verified blocks of 32 opening pairs. The [report](../../benchmarks/reporting/v64_rl.py) checks the checkpoint lineage and replays every evaluation game. It combines both colors within a start before bootstrapping 226 opening families. V61 contributes 128 mixed development starts. V63 adds 96 realistic, 32 balanced and 64 chaotic starts. Show those subsets separately for context. Only the pooled contrasts enter the screen.

```sh
nice -n 17 "$P" -B -m benchmarks.evaluation.v64_rl --players parent
nice -n 17 "$P" -B -m benchmarks.evaluation.v64_rl --players stale stale-shuffled online online-shuffled
nice -n 17 "$P" -B -m benchmarks.reporting.v64_rl
nice -n 17 "$P" -B -m unittest tests.training.test_v64_rl tests.reporting.test_v64_rl
```

A positive result for a shuffled player can come from using different positions, changing move probabilities, or noise. Compare the same opponents and openings across arms. An improvement against the frozen training opponent alone does not identify the effect of refreshing games. Sampling games at temperature 0.65 also changes the distribution from greedy play, so the collected learner's score is not a strength measurement.

## Check the positions that actually trained the policy

Use the opaque placement file supplied by the independent grader. Its entries are sorted 32-byte SHA-256 digests. The [audit](../../benchmarks/reporting/v64_rl_audit.py) reconstructs the learner turns and the sampled order from the saved games, then checks each ledger against the digests. The digest argument must come from the independent receipt. An overlap prevents qualification. An empty intersection only covers the positions included in that receipt.

The 1,268,225-placement file became available during the first round. Check those moves retrospectively. For subsequent rounds, run the independent check while the worker verifies sampled probabilities. The check compares the exact turn selection against the mask and requests a local RL stop on any intersection. It cannot change the training data. Run the first command in a second shell with the same environment after the contract file appears. Run the second after both jobs finish.

```sh
PIN=717fddc5439f6b03a94f07a3b8603204eab50f37c1dabe26583fdd0ed97f0b55
nice -n 17 "$P" -B -m benchmarks.reporting.v64_rl_audit --mask-sha256 "$PIN" --preflight
nice -n 17 "$P" -B -m benchmarks.reporting.v64_rl_audit --mask-sha256 "$PIN"
```

The audit also counts how often two games diverge under the same random draws. If the first difference comes on an opponent's turn, report it separately. Greedy choices can change at a numerical tie when the other active games change a CPU batch. A divergent line indicates that the refreshed games changed the training data. It says nothing on its own about the strength of the new player.
