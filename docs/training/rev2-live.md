# V63 trial order

The [hybrid study](rev2-hybrid.md) defines the matched teacher, regret and forecast comparisons. This note fixes the extra development checks before either BT4 student plays. None of these games counts toward the [three-seed grade](rev2-confirmation.md).

## Teacher transfer

Train 469,142-parameter Blunder on the same first 5M archive rows and the original order for seeds 6341 and 6342. Use Metal for all four fits. Score the 80% policy blend from each teacher at 5M on the 96-start screen. Check learning curves at 1M and 3M with the original 5M decay horizon.

Also test the direct pairing and the transfer to released Pawn on the [320-start development set](../../benchmarks/data/rev2_extra.py). Its builder verified 320 distinct four-ply groups and two offline Stockfish evaluations per start. The starting evaluations are close to equal. Excluding earlier families makes these prefixes unusual. Report this set separately. Save the second 96-start book for the later 10M comparisons.

* Prefer BT4 if it wins the direct comparison on both seeds of the larger set, the paired lower endpoint exceeds 50% there, and it improves the pooled score against Pawn there. Check the smaller screen for contradictory evidence. A clear reversal there calls for another comparison.
* If the direct and transfer tests disagree or are unresolved, retain L1 for the breadth comparison until a fresh seed pair or broader budget demonstrates BT4 transfer. Avoid selecting among near-ties on favorite agreement with the teacher.
* Both students also play against L1. On the original 2,048-position teacher panel, compare expected points on their chosen moves at 4,096 nodes. The development panel selected the teacher and cannot independently qualify the student.

## Breadth and confirmation

Use seeds 6351 and 6352 for 5M architecture and target comparisons. Compare Echo, feedback, reinjection, depth mixing, competing endpoints and registers with the same teacher at 80%. Compare pure teacher, fade and a constant teacher share matched to fade's mean against ordinary Echo. Judge the regret loss separately against the same model with no extra loss and the shuffled target. Use the corresponding control on the same device and training implementation. Compare against Pawn, L1 and fixed-node Stockfish in addition to direct games. Retain simpler designs when improvements are unresolved.

Check the selected recipe with fresh 10M seeds 6361 and 6362 at Blunder and 6371 and 6372 at Book against the 80% Echo reference. If ordinary Echo wins selection, use an archive-only control and add the best distinct challenger. Compare against the archive as well. Decide on a common recipe across both sizes before the sealed grade. A favorable screen alone is insufficient for promotion.

## Hardware and costs

The session has a $40 total Modal ceiling including credit-covered usage, with the account billing limit left intact. Use the H100 for the first 5M BT4 labels. Price any extension separately. Mac CPU plays all measured games. Keep GPU jobs short enough to enforce a local time cap and account for setup, validation, output transfers and shutdown. Compare training speed on complete fits. A kernel must clear its speed and loss checks twice at the same size before enabling it for development. Keep the unmodified path available throughout.

## Breadth decision before the first GPU fit

At 5M, BT4 seed 6341 scored 47.73% against the L1 student across 640 games on the 320-family book. It also scored 45.31% on the smaller screen. This rules out the required two seed wins. Complete the second seed and keep the L1 policy for the breadth comparisons. Keep the BT4 regret experiment separate.

Add a matched archive pair to the nine planned treatments. That gives 20 fits with seeds 6351 and 6352, each over the same 5M rows. Compare every treatment with Echo at 80% L1 and also with archive Echo. Compare the taper directly to its mean-matched constant share. Use the separate 320-family book to recheck apparent leaders and the difference between pure teacher and the blend. Check 1M and 3M against the same blend to identify reversals. Only the 5M games guide the shortlist.

Prefer gains in direct games that repeat by seed and hold up against Pawn and L1. Use ordinary loss, tactics, conversion and cost to resolve close calls. Treat the many correlated comparisons as exploratory. Keep an architecture or schedule change only if stronger evidence survives fresh seeds and the separate 10M opening book. Record all results regardless of ranking.

Use two B200s with four CPU cores each. The two-process benchmark qualified Blunder in both orders. Pair the two seeds of each treatment on one device and keep the same MLX training step. Each process uses a separate optimizer and random state. The 3,000-second maximum costs $13.04 at the recorded rates, including five seconds of scale-down. Stop sooner when all pairs have been returned and checked.

```sh
"$P" -B -m benchmarks.training.rev2_matrix --teacher l1 \
  --arms echo feedback reinject depth_mix endpoints registers pure constant fade archive \
  --out "$V/plans/sweep100-l1.json"
"$P" -B -m benchmarks.training.rev2_fleet --work "$W" --pilot "$V/pilot-fp32" \
  --jobs "$V/plans/sweep100-l1.json" --out "$V/fleet-sweep" --gpu B200 \
  --workers 2 --seconds 3000 --budget 13.10 --dual "$V/share-b200" "$V/share-b200-repeat"
```

Use the environment from the [hybrid procedure](rev2-hybrid.md#offline-reproduction). The command is offline. Only the additional `--execute` option starts the rental.

## Regret under the selected teacher

Before fitting either regret arm, add the same comparison under L1, the selected teacher. Reuse the four 5M Metal Echo controls from the initial transfer experiment. For each teacher fit real and within-board shuffled regret on seeds 6341 and 6342. Use the existing [regret loss](rev2-hybrid.md#what-the-new-players-learn) with no changes to the optimizer, policy, data order or evaluation. Alternate fit order between the two seeds. Keep BT4 and L1 results separate.

Compare real regret directly to ordinary and shuffled Echo. Also compare both treatments to the ordinary reference against the same opponents. Use the same opening families as the breadth screen. Require a gain over both direct controls and follow up on the 320-start set before proposing regret for 10M. A gain confined to the BT4 experiment does not justify adding the objective to L1.

The standard study supports BT4. For L1 use the [Mac runner](../../benchmarks/training/rev2_local.py) and the four jobs from the `regret` matrix after omitting Echo, changing the seeds from 6351/2 to 6341/2 and reversing the arm order for 6342. Point the league's ordinary controls at `studies/from-scratch/blunder-l1_student-6341` and `6342`.

## Checking the leading design

Both depth mixing and registers beat Echo at both seeds on the first 96 starts. Retest them on the 320 separate families. Include their direct matchup, the pure-teacher comparison and games against Pawn and L1-long. Count shared matches only once. A new design should improve direct play without trading away results against other players. Retain an unchanged control and a distinct challenger for the two-size replication even if the choice remains close.

The depth-mixing runs agreed on all 28 coefficient signs at 5M. The largest positive coefficients often recovered the initial square representation. As an exploratory check, measure the sensitivity of the fitted networks to four edits of the skip vector. Remove all skips, remove just the paths from the input, retain only those paths or exchange the two seeds' vectors. Repeat the comparison on the same 8,192 familiar development boards, tracking move loss and changed decisions. A loss increase would show that the fitted model uses a pathway. It would leave open whether a model trained without that pathway could learn an equally good strategy.

Keep the diagnostic separate from selection and the confirmation books. Neither the edited players nor the optional CUDA graph fits are candidates.

## Scheduling the 10M replication

Both sizes always need ordinary Echo with archive policy and ordinary Echo with the 80/20 L1 blend. For Book, train these controls while the 5M comparisons finish. Use a single B200 worker, one fit at a time, with the pilot's batching mode. Use exactly the same backend for any challenger at this size. Keep the second 96-start book closed until the shortlist is fixed. Only the development results from Blunder may guide this choice. The Book controls cannot influence which third model to train.

For Blunder, use Metal across the replication. The weights, seed order, schedule, input rows and checkpoint rules remain matched within each size. A difference across sizes can reflect the backend as well as the model.

The 5M confirmation of a candidate on the larger development book remains exploratory. Keep the archive comparison against both sizes on the sealed books as the promotion decision.

```sh
"$P" -B -m benchmarks.training.rev2_matrix --teacher l1 --size book --millions 10 \
  --arms echo archive --out "$V/plans/book-controls.json"
"$P" -B -m benchmarks.training.rev2_fleet --work "$W" --pilot "$V/pilot-fp32" \
  --jobs "$V/plans/book-controls.json" --out "$V/book-controls" --gpu B200 \
  --workers 1 --seconds 2850 --budget 6.15
```

These commands validate the request offline. Only adding `--execute` to the fleet command starts the rental.

## Choosing a common recipe at 10M

These rules were set before the second development book opened. At each size compare a single challenger directly to 80% Echo, and compare both to the matched archive player. Use only the 10M games to choose. Keep the 1M and 5M snapshots of the 10M schedules for learning curves. All three players face the same Pawn, L1-long and Stockfish 19 with 64 requested nodes per move. Report familiar puzzle lines and conversion separately.

The new design should beat 80% Echo at **both** sizes. For the shared comparison, average the two colors, two seeds and both sizes for each start, then resample the 50 four-ply families together. Favor a change if the lower endpoint of that 95% interval exceeds 50% and the transfer and guardrail checks show no consistent setback. Prefer ordinary 80% Echo for a close or split result. Report the separate size and seed scores even if one pooled number looks stronger. The shared calculation measures the result at these two sizes on this set of openings. It cannot isolate model size from backend.

Freeze the single preferred recipe and all inputs before using any confirmation result. The two sealed tests each require their own score, interval, seed count and guardrails against archive Echo. A combined number cannot qualify either size.
