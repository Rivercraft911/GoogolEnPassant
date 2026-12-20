# Can selective corrections help Book play past L1-long?

## Audit before fitting

Use the first 500,000-row block of the verified V63 scale cache. This is training data in archive order. Exclude this block from all pilot updates. Compare the frozen 10M Book (seed 6221, 982,214 weights, two passes in one call) with L1-long and the archive. Rebuild the exact policy used in training. On boards where the archive scored L1's choice more than 0.10 below its recorded best, the initial report counted 4,750 cases. The blend's favorite had a higher score in 2,548. The remaining 2,202 cases are our candidate corrections.

* Grade all 2,202 pairs, 512 random cases where the blend did switch, 512 random cases where an unchanged favorite trailed by at most 0.10, and 1,024 random rows from the whole shard. Use seed 640121. Sample controls before any engine grades. Overlap across groups is possible.
* For every row, compare the archive best, L1's favorite and Book's actual favorite. On the uniform sample also include a 4,096-node unrestricted Stockfish suggestion. Grade each distinct candidate independently from the board after the move. Use Stockfish 19 at 4,096 and 16,384 requested nodes per child, new game state per query, one thread per engine, 1 MiB hash, and no tablebase. Score win plus half draw from the mover's perspective. Check immediate terminal results first. Archive inputs lack earlier moves and clocks.
* Count changes of sign, ties, and serious errors (at least 0.10 expected points behind the proposed alternative). Include negative and zero effects in mean gains. Report the screen's observed yield and the total probability mass a swap would move. Separate positions with at most 12 pieces and placements seen by the parent in any of four orientations. A lead over 0.25 between L1's two highest legal probabilities cannot be overturned by a 20% archive share in exact arithmetic.
* Treat the two budgets as a check on sensitivity. Archive evaluations and the new engine have common ancestry. Neither the proposal's success within selected cases nor the random rows establish the prevalence of mistakes in games.
* Proceed to a matched development pilot only if the mean gain over the shared favorite is positive on the deeper audit with a positive lower 95% bootstrap endpoint and there are at least 128 instances where Book agrees with L1 and both budgets favor the recorded alternative by at least 0.10. Check the same signal on separate blocks after excluding parent overlap. Keep ambiguous positions unchanged.

The pilot will compare entropy-preserving swaps of the two probabilities against the identical examples with unedited targets and against ordinary replay. Use the same initial checkpoint, optimizer, order, number of visits and inference rules. Freeze sampling and learning details after the supply audit and before fitting. Treat fresh model decisions, free games and tactical and endgame checks as distinct outcomes. This is a development screen. Use only the old development panels and openings. Leave the reserved scale tests closed.

## Matched pilot

The [audit](../../benchmarks/results/v64-correct-audit.json) passed on blocks 0 and 1. They supplied 858 and 894 shared unseen choices with a large gap at both budgets. Freeze the following pilot before fitting.

1. Start from Book seed 6221. Exclude all placements in its original 10M using the four orientations from V63. Use block numbers starting at zero. Train on blocks 2–9 of the filtered archive and reserve blocks 10–11 for a fresh development test. No position used in the supply audit enters the updates. Keep matches, puzzle and endgame panels separate.
2. Choose 4,096 examples at random from shared persistent mistakes, with a score gain of at least 0.10 at both node budgets. For the edited arm exchange only the two slots in the **80/20 target**. Preserve every other probability, entropy, and the archive value. For the unedited arm keep the same examples and all original targets. Fill the remaining 28,672 rows in both arms from an ordinary random sample of eligible training positions. For the replay control replace those 4,096 examples with ordinary random positions from the same sample pool. Keep the replay pool disjoint from the selected examples.
3. Fit all weights with FP32 Adam at 0.00001, batch 128, one shuffled pass of 32,768 positions and 256 updates. Use ordinary policy cross-entropy and half weight on value binary cross-entropy. Sampling seed 640122 selects the examples. Training orders 640123 and 640124 use the same indices for each arm. These are shuffles of one dataset starting from one parent. All arms play from the current board with 982,214 weights and no search.
4. On the two new development blocks draw 2,048 previously unseen persistent decisions where the parent agreed with L1, before seeing any engine grades. Also draw 4,096 ordinary unseen rows uniformly, independently of that difficult sample. Use sampling seed 640125. Count the share choosing the archive alternative. Grade every distinct chosen move and the archive alternative at 16,384 nodes per child, with the audit settings. Compare signed score and error frequency (at least 0.10 behind that alternative) for all rows in each group, including unchanged moves, ties and unfavorable outcomes. Estimate paired intervals by resampling positions after averaging shuffles. Keep the frozen parent's selection bias in mind.
5. For the free-play screen use both colors on the 96 old V63 **screen** starts. Compare edited against unedited, replay, and the parent. Play all three arms against L1-long and Pawn. Use the same opponent and starts within each comparison. Resample whole four-ply opening families together. Count unresolved games as losses in lower score bounds. Also evaluate the parent and every arm on V59 ordinary boards, 10,000 public puzzle lines, and V60 extra winning and drawn endings. Keep guardrails of at most one percentage point loss on complete lines and two points on each ending metric.
6. Advance only with fewer serious errors on the difficult decisions against both controls, no clear loss on uniform decisions, at least 55% head-to-head versus unedited and replay with paired lower 95% score endpoints over 50%, no regression against L1 or Pawn, and guardrails within margins. Report uncertain intervals. A positive screen would still need fresh pretraining seeds and unopened tests.

Use each 500K block once for selection. The experiment is a targeted update after supervised training. It cannot establish the effect of applying this rule throughout pretraining. The sampled rows are from the future pretraining pool and are development data only.

## Reproduce the supply audit

Use the [V63 scale cache](rev2-scaling.md#prepare-the-30m-comparison-on-the-ssd) with its original selection and Book 6221 on the external drive. The commands below use CPU inference and up to two Stockfish processes. They read only the specified sample blocks and the original training inputs. All arrays, grade records and temporary files stay on the drive.

```sh
export W="$PWD/../work" PYTHONPATH="$PWD/src:$PWD"
export TMPDIR="$W/v64/corrections/tmp"
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P="$W/.venv/bin/python"
"$P" -B -m benchmarks.data.v64_correct --work "$W" --shards 0 1
"$P" -B -m benchmarks.evaluation.v64_correct --work "$W" --shards 0 1
"$P" -B -m benchmarks.reporting.v64_correct_audit --work "$W"
```

The report is saved as `$W/v64/corrections/audit.json`. A `STOP` file under `v64`, `v64/corrections`, `v63/control` or `v63/scale-cache` requests a stop. Rerunning with identical arguments reuses complete verified files.

## Run the matched updates

After blocks 0–11 of the same cache have been published, run from the checkout with the variables above. The first command predicts Book's choices on potential errors. The second regrades only shared unseen choices in training. Step `test` samples evaluation positions without seeing engine grades.

```sh
"$P" -B -m benchmarks.data.v64_correct --work "$W" --shards 2 3 4 5 6 7 8 9 10 11
"$P" -B -m benchmarks.evaluation.v64_correct --work "$W" --shards 2 3 4 5 6 7 8 9
"$P" -B -m benchmarks.training.v64_correct --work "$W" --stage pack
"$P" -B -m benchmarks.training.v64_correct --work "$W" --stage test
"$P" -B -m benchmarks.training.v64_correct --work "$W" --stage fit
"$P" -B -m benchmarks.evaluation.v64_correct_checks --work "$W" --stage panels
"$P" -B -m benchmarks.evaluation.v64_correct_checks --work "$W" --stage choices --workers 2
"$P" -B -m benchmarks.evaluation.v64_correct_checks --work "$W" --stage games
```

The two evaluations for each move run in the same pinned Stockfish binary with a cleared game state. They share systematic errors. The second training order reverses the order of fitting the three arms. Training examples and gradients never pass through the evaluation commands.

## Check what a missing score hides

This secondary question arose **after** the 1,024-row random audit. Out of 770 decisions shared by the frozen parent and L1, the archive choice led by at least 0.10 at both engine budgets in 36 cases. In 22 of the 36 the archive had no score for that shared favorite. Fifteen of the 22 already had a different move on top of the 80/20 target. The first study required a measured archive gap and an unchanged favorite. It captured only two of these 36. These retrospective counts have no role in evaluating the first pilot.

Before inspecting the 4,096 independent uniform decisions from blocks 10–11, fix this follow-up.

* Grade the archive favorite and the frozen parent's favorite at both budgets, using every uniform decision. On decisions shared by Book and L1, compare (a) an unscored favorite, (b) a favorite with a recorded gap over 0.10 and (c) the remainder. Include cases where the blend already favors the alternative. Record signed gains and reversals, stable wins and losses, and the fraction of shared mistakes recovered. Estimate the number of expected corrections per million screened positions and probability mass transferable per thousand. Report the cost of shallow screening with deeper rechecks only on apparent mistakes. A trigger never treats a missing score as a loss.
* Require at least 32 stable unscored cases, more than twice as many as the first method captures, and a positive lower endpoint of a 95% bootstrap interval for mean signed gain on **all** unscored shared choices at 16,384 nodes. This is a supply check. Both engine grades come from one engine family. None of these moves are training targets.
* If the primary pilot fails and this check passes, test a single broader correction. Score disagreements between the archive favorite and the shared Book/L1 choice whenever the latter lacks a score or trails by more than 0.10. Require a gain of at least 0.10 after both 4,096 and 16,384 requested nodes per child. Move 80% of the probability assigned to the inferior move in the blended target onto its verified alternative, even when the target already prefers that alternative. Bind training to blocks 12–15 and keep blocks 16–17 entirely separate as development data. Reserve blocks 18–19 for possible replication after an initial success. Keep evaluation examples independent of training. Freeze batch sizes, order, and decision criteria before any follow-up fit.

### Development sample amendment before grading

The planned 2,048 difficult positions were unavailable after the placement check. Of the 1,681 shared persistent choices in block 10, 1,582 were absent from the parent's training data. Only 99 of 1,769 were absent in block 11. Use all 1,681 eligible choices across the two blocks, with the original sampling seed. The 4,096 uniform decisions, training blocks and separate follow-up blocks stay as declared. This change was fixed before grading the new positions or finishing the first fit.

## Verify the reports

An additional audit on the ordinary 4,096 positions uses only frozen Book and archive moves. Run it after packing the test and separately from other engine calls. The pilot report requires complete choices, safety panels and match logs. It replays the games, verifies target tensors and model identities, and reads every individual decision.

```sh
"$P" -B -m benchmarks.reporting.v64_correct_omitted --work "$W"
"$P" -B -m benchmarks.reporting.v64_correct --work "$W"
```

The reports go to `$W/v64/corrections/omitted.json` and `$W/v64/corrections/result.json`.

## Follow-up after the supply check

The 4,096-row independent check passed. Freeze a second supervised pilot with the same update count, shuffles, checkpoint, controls and advance criteria. Prepare its labels locally. Begin training only if the first method falls short.

* Sample 16,384 unseen positions per block from 12–15 where L1's favorite is unscored or trails the archive favorite by over 0.10. Use separate random draws with seed components 640221 and the block index. Run Book once on these candidates. Keep only shared choices. Grade each distinct pair at 4,096 nodes first. Spend the larger budget only on apparent gains of at least 0.10. If fewer than 4,096 pairs survive both checks, report the shortage and keep all evaluation blocks separate.
* Uniformly sample 4,096 passing pairs with seed 640222. On these rows transfer four fifths of the shared move's **blended** probability to the archive alternative. Keep the remaining entries and the value target unchanged. This is a stronger intervention than the first method and can change entropy. The comparison to matched unedited targets tests the complete intervention. Its two changes in selection and strength cannot be separated by comparing the two pilots.
* Draw the matched replay rows from the same four blocks, outside the selected pairs and the original 10M exposure index. Use the same 28,672 shared background rows and 4,096 ordinary replacements scheme as before. Evaluate on blocks 16–17, drawing 1,681 unseen shared proposals from the broader trigger **before** engine grading, plus 4,096 independently sampled unseen rows. Use seed 640225 for this sample. Retain the same paired 16,384-node decision grade. Never use these grades for updates.
* Play the two shuffles in both colors on the 128 old V61 development starts (128 four-ply families), separate from the V63 screen. Keep the same opponents and safety panels. Neither opening set is a fresh release test. A successful follow-up requires a separate checkpoint seed and fresh evaluations before considering scale.

### Reproduce the broader screen

Run only one grading command at a time to stay within two Stockfish processes. The first command packs the proposal sample and grades all eligible pairs. The second packs fresh choices without grading them. Finish the original pilot before starting this follow-up fit.

```sh
"$P" -B -m benchmarks.data.v64_correct_broad --work "$W" --shards 12 13 14 15 --grade
"$P" -B -m benchmarks.data.v64_correct_broad --work "$W" --shards 16 17
"$P" -B -m benchmarks.training.v64_correct --work "$W" --stage pack --broad
"$P" -B -m benchmarks.training.v64_correct --work "$W" --stage test --broad
"$P" -B -m benchmarks.training.v64_correct --work "$W" --stage fit --broad
"$P" -B -m benchmarks.evaluation.v64_correct_checks --work "$W" --stage panels --broad
"$P" -B -m benchmarks.evaluation.v64_correct_checks --work "$W" --stage choices --broad --workers 1
"$P" -B -m benchmarks.evaluation.v64_correct_checks --work "$W" --stage games --broad
"$P" -B -m benchmarks.reporting.v64_correct --work "$W" --broad
```

The broader comparison has a separate directory under `$W/v64/corrections/broad`. The order seeds are shared across pilots. No training or decision-test rows are shared.

## Check whether the edits changed the preferred move

This exploratory analysis was added after the first narrow fit. It does not affect the advance criteria. For each model, measure the log probability ratio of the archive choice to the shared Book/L1 move, the probability of each and how often each wins outright. Run this on the 4,096 selected examples and separately on the 1,681 unseen proposals. The selected examples have passed both engine checks. The unseen proposals have no engine filter. Comparing each arm with the same unedited examples measures how the edits changed the model. These two different samples cannot establish a generalization gap by comparing their means directly.

```sh
"$P" -B -m benchmarks.reporting.v64_correct_mechanism --work "$W"
"$P" -B -m benchmarks.reporting.v64_correct_mechanism --work "$W" --broad
```

Each pilot report also compares the piece placements used in training and development against both opening books, ordinary boards, every puzzle decision and every endgame start. It reports overlap within the development audit separately from training overlap.

The initial edited model assigned less probability to the shared favorite. To see where that probability went, on boards with three or more legal choices we also report the archive move's share of the remaining distribution, `p(archive)/(1 − p(shared))`, and the total probability of all other moves. This exploratory follow-up can distinguish a more specific preference for the alternative from probability spread across many moves.

For a second diagnostic, split the unseen proposals by the frozen Book's ratio `p(archive)/p(shared)`. Use at least 0.8, 0.5 to below 0.8 and below 0.5. Count the parent's errors and the signed sum of substituting the archive alternative on all decisions once. Count all model switches, errors repaired and errors introduced over **both** shuffles. Allow a third move to repair an error. Use the same error cutoff of at least 0.10 expected points behind the archive move. Run the diagnostic after the pilot's decision grades are complete. Ratios for the first narrow fit were available when we chose these bins. The full panel had yet to be graded. Fifteen of its boards were also part of the earlier uniform audit.

## Can a frozen Book identify its confident mistakes?

This small diagnostic follows both pilots' near-tie observations. Lock the protocol before any readout fit. The question is whether a cheap score computed from existing action features can overturn **more than two-to-one** preferences selectively. A linear preference term alone is already present in the previous experiments. Moving probability δ from the shared favorite to an alternative changes cross-entropy by δ times their logit difference.

1. Freeze the original Book 6221. Reuse only the narrow and broad **training** source blocks 2–9 and 12–15. Check that each canonical placement is unique and absent from Book's pretraining. Split placements before matching and fitting. Take the SHA-256 digest of `v64-readout-1` followed by the placement key. First byte below 170 goes to training, the rest to the test. These are new splits of existing development data.
2. Require Book and L1 to agree and Book to assign the favorite over twice the probability of the recorded challenger. For a positive example the challenger must gain ≥0.10 at both engine budgets. A negative example requires the reciprocal ≥0.10 for the shared favorite on a different board. Reuse verified grades. On broad blocks only, complete the missing 16,384-node rechecks for shallow negatives, up to 1,024 randomly sampled per block with seed components 640331 and block index. The two grades share one engine family.
3. Within each split match without replacement, by source (narrow, broad scored or broad missing) and material (≤12 pieces or more). Use maximum absolute differences of 0.05 in Book's top probability, 0.075 in L1's top probability and 0.25 in Book's log probability ratio. Match the negative cases with fewest available partners first, using squared distance in units of those limits. Break ties in source order.
4. Fit a zero-initialized, 69-weight linear score per legal move. Inputs are the existing 32 judge activations, 32 direct endpoint products and five confidence features. Those five are the incumbent indicator, probability, logit gap capped at eight, its square and its product with top probability. Minimize average logistic loss on the **difference of the two new scores** with targets 1 for positives and 0 for negatives. Divide each feature difference by its training root mean square and regularize with 0.05 times half the squared weight norm. Fold normalization into the weights. Add the score to the frozen logits on **all** legal moves. No archive move identifier, teacher, judge grade or search is available at inference.
5. Compare the five confidence features alone and 32 full fits with labels swapped on half the training pairs (round down, seed 640332). Average shuffled outcomes within each held-out pair. Count a repair only when the challenger becomes the unrestricted choice on a positive board. Count any departure from a verified teacher-right move on a negative board as spoiled. Report third moves separately. Compare the two residual score differences within a matched pair as a diagnostic, with ties worth half.
6. Require at least 96 training pairs and 48 test pairs. Advance only at ≥20% repairs, ≤10% spoiled and ≥10 percentage points net (repairs minus spoiled), with positive lower 95% endpoints for net and for its paired gains over both controls. Use 20,000 bootstrap samples of whole held-out pairs with seed 640333. This balanced challenge cannot estimate prevalence or a game score. A positive result would still need a separate ordinary-play test.

Run both pilot reports first. The readout command records the matched placement hashes, grades from the single Stockfish worker, 69 weights and all controls under `$W/v64/corrections/readout`. The probe uses the original frozen weights, independent of the continuation checkpoints.

```sh
nice -n 13 "$P" -B -u -m benchmarks.training.v64_correct_readout --work "$W"
```
