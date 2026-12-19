# Rev 2 local trials

The [original development plan](rev2-hybrid.md) covered the larger teacher, move regret and two-ply forecast. Both sizes [passed confirmation](../results/rev2-confirmation.md). The [scaling proposal](rev2-scaling.md#proposed-decision-order) describes the work after these trials. The original criteria below remain fixed.

Written before fitting V61. The question is whether the same recipe can reliably beat the first Echo recipe at two sizes. A positive result justifies a larger experiment. It cannot establish a rating or predict performance after a billion positions.

## What qualifies

Freeze one recipe before opening either confirmation book. Compare it with ordinary two-pass Echo on the same examples from scratch at each size. Match common initial tensors, data order, batch size, update count and schedule. The baseline uses the original archive labels. Count all additional supervision, data generation, training time and inference latency separately. Also compare with a teacher-only run during selection to distinguish a better target from a better architecture.

* **Blunder** has at most 471,028 inference parameters. **Book** has fewer than 1M. Both must pass. Holy Hell near 10M only needs a feasibility test.
* Train three fresh pairs at each size. Target 10M ordinary positions per player. Use the same held-out 256 openings within a size, both colors, with distinct books for the two sizes. Half the starts use a frozen opening policy and half use random legal moves. Play greedily with one network call per decision and no successor evaluation. Both sides use queen promotions. Draw claims are automatic.
* Require at least 55% of match points, a two-sided 95% lower bound above 50%, and scores above 50% in at least two of three seed pairs **at each size**. Average both colors and all seeds per opening before 20,000 bootstrap resamples. Count unresolved games as losses for the lower bound. Report each seed separately. The interval is conditional on the fitted players.
* After freezing the recipe, measure complete solutions on the sealed 8,192 V45 puzzles, allowing alternative final mates. Play 1,024 winning and 1,024 drawn four-piece starts to completion against tablebase replies, excluding both V60 panels. Compare mean paired differences over the three seeds. Maximum tolerated losses are one percentage point on puzzles and two each on wins converted and draws saved. Report paired intervals. Flag unresolved uncertainty if the interval crosses a margin.
* Report transfer games against the corresponding release, released Pawn and L1-long separately. L1-long also supplies some training targets. The public puzzle set and older matches are familiar diagnostics.

### Additional Stockfish comparison

Play the archive and candidate checkpoints against the same opponents on the transfer book. In a separate `--stage stockfish --engine PATH` pass, add the pinned Stockfish 19 binary at **64 and 1,024 requested nodes per move**. Keep the two budgets separate. Play both colors. As in the [match runner](../../benchmarks/evaluation/rev2_matches.py), claim draws immediately and retain incomplete games as bounds. Only the engine can search or underpromote. These extra comparisons leave the primary decision unchanged.

Use one thread, 1 MiB hash, default evaluation network, maximum skill, no strength handicap and no tablebases. Send a [new game](https://python-chess.readthedocs.io/en/latest/engine.html#chess.engine.Protocol.play) before each move so that interleaved boards cannot share search state. The engine receives the full move history. Requested node limits can be exceeded. Report the binary hash and settings with each result. Neither budget represents unrestricted Stockfish strength or a rating.

## How to choose

Use an independent development book and the V59 ordinary panel. Protect final starting placements, puzzle paths and endgame positions from training under file reflection and color reversal. Retain complete match histories and hashes. Unknown shared game ancestry and later transpositions remain possible.

1. **V61.** Compare archive Echo with Echo trained on 80% L1-long and 20% archive policy probabilities. Keep the archive value. With the same blend compare centered Echo 2, a third shared pass and a learned feedback path. The last sends first-pass move evidence back to the source and target squares before pass two. Use a short pilot and then 1M boards. Additional hypotheses must be recorded before their comparison.
2. **Consequences.** Force two plausible moves on the same board during data generation. Record value after a reply, after eight plies and at termination. Compare preferences across independent continuations and opponents. Test a matched control with swapped targets. Keep these continuations out of inference.
3. **Selection.** Advance promising recipes to 5M boards. Prefer paired play, then ordinary loss and throughput for close results. Track performance at equal visits and elapsed time. Keep a simple teacher-only candidate eligible. Freeze the chosen recipe, exact budget and seeds in a separate record before confirmation.

Keep all artifacts local to the SSD. Use one GPU trainer at a time, resumable checkpoints and a shared stop file. Preserve release weights. If no result clears the criteria, report which checks failed and keep the confirmation data separate from subsequent development.

## Training schedules

The 250K pilot on seed 6101 used the V59 schedule (batches of 128, 32 warmup steps). The archive model struggled to learn board values. For the 1M comparison also test both the original and blended labels using the V27 release schedule (batches of 512, 256 warmup steps). Both schedules use the same Muon and AdamW rates as V27, a short last batch per shard and a final quarter of linear decay. Use seeds 6111 and 6112. Keep the V27 schedule as the reference for the final matched comparison so an unstable small-batch archive run cannot qualify a new recipe.

## Small lookup experiment

[Cheng et al.](https://arxiv.org/abs/2601.07372) use learned lookups for recurring token sequences. Our adaptation asks whether the pieces facing one another across a square are worth remembering. Take the first visible piece along each of eight rays. For each opposite pair, fetch two numbers indexed by direction class (straight or diagonal) and the two piece codes. Missing pieces contribute zero. Add the eight numbers to the first eight channels of that square before the first block.

Use plain Echo (469,142 weights) and the same lookup with perpendicular pairs as controls. Both lookup models add 576 weights starting at zero. Compare the same blended labels on 65,536 positions and seeds 6121–6123, batch 128, against the V59 development panel. Advance to 1M only if the opposite-pair model saves at least 0.010 nats versus plain Echo, beats both controls on at least two seeds each and has positive lower 95% paired loss savings against both. Allow at most 0.2 percentage points lost in archive agreement against Echo. Record speed separately.

## Can a head skip the board?

[OpenAI's gpt-oss](https://deploymentsafety.openai.com/gpt-oss/architecture) gives each attention head a learned term in the softmax denominator. Try one such logit per block and head in Echo. A head can put some weight on a zero vector. Compare the same three seeds and advancement criteria as the lookup, with plain Echo and a fixed zero logit as controls. [Anthropic's HeadVis](https://transformer-circuits.pub/2026/headvis/index.html) motivates checking what a head contributes to the result. If the learned version advances, disable its learned logits and measure the change in held-out decisions.

## How to test consequence labels

Use one position per completed source game, half with at most twelve pieces. In separate continuations force the frozen Blunder favorite and the Book favorite. When they agree, use Blunder's second move as the alternative. Randomize the two slots. Continue each choice against Blunder and Book independently with Blunder playing the original side. Within a rival, both choices use the same stream of random quantiles. Retain the full histories, including draw rights. Discard the entire comparison if any line hits its cap.

The first 512 decisions are for diagnosis only. Select by value after two plies, eight plies or the final score against one rival. Grade each preference on terminal points against the other. Swap the rivals and average within each root. Ties receive average points. Measure gains against always playing Blunder's favorite. Preserve the two material groups in resampling. This checks the labels before investing in student updates.

## Can a student act on a better forecast?

Fit the 61M release Blunder on 4,096 other decisions once each. For each horizon, average the two rivals' scores for move A minus those for move B. If the difference is `g`, the desired probability is `(1 + g) / 2`. Apply binary cross-entropy to the **change** in A's log odds relative to B since the frozen parent. A tie should leave those odds alone. Add the forward KL divergence from the frozen policy over all legal moves with weight one. Use Adam at 0.00003, batches of 64, FP32 and shuffles 6141 and 6142. All three horizons get a paired control that negates the difference. Fit the policy and its shared board encoder. No extra inference parameters.

On the diagnostic 512, report the paired change in terminal points if restricted to the two proposals, how often an unrestricted choice leaves that pair and the effect on ordinary loss. Play unrestricted games on both colors of the 128 development openings against the frozen parent. Keep the two- and eight-ply experiments separate from the terminal experiment. A label must beat its swapped control and improve unrestricted play over the parent with a paired lower bound above 50% to warrant a larger trial. These are exploratory checks on the same development panels.

## Further schedule and label controls

Repeat the 250K archive pilot with 256 warmup updates at the original batch size of 128 and seed 6101. Compare variation of the value logits and development loss to diagnose the early collapse. Keep this check separate from promotion.

At 5M compare the archive, the blend and a 100% L1-long policy target using the release schedule. All three retain the archive value target. Use Blunder seeds 6131 and 6132. Grade the same 128 opening pairs at both seeds and use the previous V60 extra set for an early check of four-piece play. Keep the V61 confirmation cases closed.

At 1M run a separate check of the information in the labels, alongside the two release-schedule seeds 6111 and 6112.

* Keep the same 80/20 blend but permute the teacher probabilities among **unscored** legal moves within each row. Leave the scored moves alone. This control keeps probability mass and entropy while removing the teacher's ordering among unknown alternatives. It cannot advance.
* Give the archive the right to redistribute only the probability the teacher already assigns to scored moves. Leave the unscored probabilities unchanged. This makes a single known score uninformative about other moves. Use the same 80/20 blend after redistribution. Compare with both the original blend and the teacher alone. Only advance this adjustment to 5M if it beats the blend in both seed matches and in mean development loss.

## Exact consequences in a separate endgame experiment

Start from the 61M Blunder release and use the [V46 training candidates](../datasets/quality.md) in six material groups. Exclude protected positions and the ordinary development boards. Play no tablebase moves at inference. The two objectives differ only in how they treat a choice among equally good moves.

* Maximize the total probability of the moves that preserve the best outcome.
* Give all of those moves an equal share of a unit target.

Add the forward KL from the frozen parent with weight one in both arms. Train once at batch 128, FP32, Adam at 0.00003 and seeds 6151 and 6152. Test full conversions and draws on the 512 V60 extra starts in two other material groups. Compare with the same parent on the development book, ordinary loss and familiar puzzles. This separate update uses additional boards, so it cannot count as a matched primary win.

## Follow-up on the small screens

The opposite-piece lookup passed its 65,536-position screen. The learned attention logit did not. Run the lookup and perpendicular control to 1M on the release schedule with seeds 6111 and 6112. For the added architecture to justify a 5M trial, require lower mean loss and a positive match score difference against plain blended Echo, with no more than 10% extra update time. Test whether removing the trained table changes held-out decisions.

## Learning curves and cost

Retain 1M and 5M checkpoints inside each final 10M fit. Play the two sides at those checkpoints on the **development** book. They still have the high learning rate of a longer schedule. Use these games only to describe scaling after the recipe is fixed. No interim checkpoint can replace a final player.

Report time in optimizer updates excluding cache preparation and grading. Compare ordinary loss at common elapsed time by interpolating between recorded observations. Also charge the full cost of teacher inference once for a single student and once across all six confirmation students sharing the cache. As a practical check, compare each leading 5M player with the earlier V27 Blunder trained on 10M boards, seed 2701, on the development book. This last comparison allows twice as many boards and uses a different seed and order.

## Can the rest of a game teach more than its first decision?

The 4,096 comparisons yield 16,384 complete continuations. Use their later decisions in a separate exploratory update to the release Blunder. Omit the forced first move and every action chosen by Book. Blunder sampled the remaining actions from its legal policy at temperature 0.65. Use that temperature for both the frozen and updated probabilities of the sampled moves.

Compare three returns. Give the mover its terminal points, its frozen value after two plies (terminal points if the game has ended), or the result of another continuation assigned by a fixed shuffle within rival and starting material group. Shuffle entire game outcomes from the original side's perspective. Subtract the frozen value before each move. This baseline asks how much better or worse the game went than the position suggested.

Use one pass of the [clipped policy objective](https://arxiv.org/abs/1707.06347). Clip the probability ratio to 0.8–1.2 for the pessimistic estimate. Add the forward KL divergence from the frozen legal policy at temperature one with weight one. Use Adam at 0.00001, batch 128, FP32, seeds 6161 and 6162. Match initial weights and training order within each seed. These are fixed logged continuations with correlated moves and two opponents. There is no online rollout loop.

Require the terminal arm to beat the shuffled and two-ply controls on the same paired development matches against the frozen release, with a lower 95% bound above 50% against the parent, before testing larger batches of games. Keep this self-play update separate from the 10M comparisons.

## How noisy is one finish?

On the 4,096 training decisions a single terminal observation was a worse guide to play against a different rival than the value after a reply. Check whether repeated observation changes that. Keep the forced alternatives, frozen players, starting histories and temperature fixed. Add three independent continuations for each move and rival using seeds 610213–610215. Exclude a root from all comparisons if any continuation is capped or enters the protected set.

At each horizon choose by the mean of one, two or four samples against one rival. Average equally over all subsets of that size. Grade terminal points against the other rival averaged over its four independent samples. Swap the rivals and average within each root. Bootstrap roots within the two material groups. Compare four finishes with one finish, with four one-reply estimates and with the frozen choice. This is an offline test of training information. No evaluated player can simulate continuations to choose its moves.

## What do the final games tell us?

Report the two opening sources separately alongside the pooled confirmation score. Recompute every decision after the opening in the primary games with a batch of one. Count disagreements with the recorded moves and inspect their logit differences. Keep the original matches for the decision.

After freezing the recipe, check move quality on all 8,192 familiar V59 development boards and separately on boards with at most twelve pieces. Follow the [V59 grading method](../results/echo2-speed.md#v59-does-replay-help-at-one-million-positions). Stockfish 19 gets 4,096 nodes to grade a move already chosen by the player. Use expected points from the mover’s perspective. Average paired differences across seeds before resampling boards. These estimates are descriptive. They play no role in training, move selection or the pass criteria.

## Three additional opening suites

We added [three opening suites](../datasets/opening-suites.md) after the 1M schedule comparison and before recipe selection. Keep the original confirmation intact. Evaluate the same three pairs of 10M players on each of these suites, swapping colors. Use the same supplemental starts for both sizes. Report each suite separately. Never pool them with the primary score.

* **Realistic** starts at an established line of 10–26 plies in the [Lichess opening collection](https://github.com/lichess-org/chess-openings/tree/48a8c0e733facfdc9a3723fe882e51ec28014074). Exclude positions outside ±125 centipawns. Cover a range of openings without trying to reproduce their frequency in human play.
* **Balanced** draws other named lines that fall within ±25 centipawns at both budgets. Color swaps alone can hide a suite where one side already has a winning position.
* **Chaotic** samples eight legal plies uniformly. Exclude four-ply positions in the named lines or earlier books. Keep unusual starts within ±150 centipawns to avoid games that are already effectively decided.

Use Stockfish 19 offline with fresh searches of 16,384 and 131,072 nodes per start. Apply each limit at both budgets. Exclude mate scores and starting placements seen in the V27 training sources, protected panels or original books. Sample 128 starts per suite. Separate the named lines by their position after ten plies. Common early moves remain possible. Report uncertainty by resampling groups that share a four-ply placement together. Freeze all suites before any 10M match. No tested policy helps choose a position.

## Can the recipe reach a release budget?

Keep the six confirmation pairs first in the queue. With remaining local time, test the frozen recipe at the two other relevant scales.

* **More weights.** Fit Holy Hell twice at 1M, seed 6231, batch 512 and 256 warmup updates. Compare archive training with the selected recipe. Report throughput, loss, development games and puzzle diagnostics. This is a feasibility test with one seed.
* **More training.** If enough time remains for an uninterrupted full run, train Book on the first 30M boards, matching the released Book's initialization seed 2701 and separate order seed 27000. Use 58,620 updates. The release switched its planned horizon from 61M to 30M after 5M, during the constant-rate part. Planning 30M from the start gives the same warmup, plateau and decay. Check the original order and initialization before fitting.

For the 30M comparison, play both colors on all 512 previously reserved starts against the released Book. Report the score against Pawn and L1-long on the separate transfer book. Check complete lines and four-piece games against the released Book with the same panel rules. This longer run compares a single seed with an existing checkpoint. It cannot replace either 10M result.

## How much do we need the teacher?

The 1M blend experiment distills L1-long. A win over an archive player cannot establish a win over L1. Add two separate tests before the 5M runs.

1. **Stop using the teacher.** At 5M include an Echo that begins with 80% teacher policy. Keep that weight to halfway, decrease it linearly to zero at three quarters and finish with archive training alone. Use the midpoint of each 500K shard. Compare with constant 80%, constant 100% and the archive on seeds 6131 and 6132. This recipe can advance under the same selection criteria as the other fits. It tests whether a student retains what it learned. The archive still comes from engine evaluations.
2. **Question the teacher.** Run an independent experiment after freezing the 10M recipe. Use the first confirmation Blunder, seed 6211. On fresh positions from self-play by the original Blunder, collect cases where the student and L1-long choose different moves. Propose both moves, without passing either player's confidence to the learner. Keep up to 4,096 decisions in each of two equal groups, at most twelve pieces and more than twelve. Use complete histories, one decision per source game.

Continue both choices four times against each released Blunder and Book. The frozen student plays subsequent moves for the original side. Use temperature 0.65 and the same random draws for each pair. Discard any incomplete set. First ask whether choosing by the four finishes against one rival improves over L1 on terminal points against the other rival. Swap the rivals and average as in the earlier consequence study.

Fit two shuffles of the same student, seeds 6241 and 6242, with the one-pass preference objective above. Compare observed terminal preferences with always favoring the teacher by the same absolute margin and with reversing the observed preferences. Count ties equally. Play each update against the frozen student and L1 on each of the three supplemental suites. Compare with the frozen student against L1 on the same starts. Keep these exploratory updates out of the matched 10M grade. Even a gain over the student leaves a separate question of whether it beats the teacher in unrestricted play.

## Where does the student already improve on a teacher choice?

After locking the recipe, also score L1-long on the same complete puzzle lines and four-piece games. Compare each student's newly solved and newly missed cases with that fixed reference. Keep the archive reference for the qualification decision. Training overlap with L1 is unknown.

On the 8,192 ordinary boards, add L1's own move to the offline grading above. Count identical moves. Among disagreements count how often the student gains or gives up at least 0.05 expected points. Report the paired change over **all** boards and over the late subset. Separately take the better grade of the two moves on each board to measure the room for improvement if a student knew when to disagree. That last number uses the answers and will exaggerate the benefit when the judge is noisy. No player gets to use the judge or compare moves at inference.
