# Do extra passes help at inference?

[Measured results for the 10M models](../results/rev2-passes.md)

Every confirmed Echo learned to use its four board blocks twice on each decision. After the [1M three-pass training test](../results/rev2-development.md) and the [earlier inference experiment](../results/scale-screen.md#does-an-extra-pass-help-a-trained-player), repeat the inference comparison on the actual 10M blend models. Use all three fits of Blunder and Book. These are development experiments.

## One decision

Load the verified two-pass model normally. For a single call, apply the same shared blocks one, two, three or four times. Score legal moves once after the last pass. The opponent, matches and previous positions never enter the network. Restore the original depth even if interrupted. The [implementation](../../benchmarks/reporting/rev2_passes.py) leaves all weights and stored model records unchanged. The two-pass path uses eight block applications. Three uses twelve and four uses sixteen. The embedding and move head still run once.

## Compare with two passes

The [plan](../../benchmarks/results/v63-passes-plan.json) fixes the same six checkpoints, the same 320 openings used for the [size comparison](rev2-size.md) and the order of the tests. The main question is whether a third pass wins more games against the same two-pass player. Four passes also tests additional depth. One pass measures how much the trained second pass contributes.

* For each change of depth and size, play 1,920 games on CPU. Pair colors on each starting position and keep the opponent's weights identical. The six comparisons total 11,520 games. Use the usual 320-ply limit. Each unfinished game contributes a range of zero to one. The raw match files seat the two-pass baseline first. Reverse both scores and intervals to report the altered player's perspective.
* For each depth, measure ordinary move loss and top move agreement on 8,192 boards, 10,000 complete public puzzle lines, 256 winning endings and 256 drawn endings. Count gained and lost puzzle lines separately. Reuse the verified two-pass records.
* Draw 20,000 bootstrap samples of opening families or cases after averaging across seeds and both colors where applicable. Intervals describe the tested players. These familiar cases and openings cannot change the independent decision.

An extra inference pass applies the shared blocks to a hidden state the player never encountered at that depth during training. A drop would test this specific way of increasing computation. A model trained from the start to use more passes is a separate experiment.

## Reproduce locally

Set `P` and `W` as in [confirmation](rev2-confirmation.md#preview-the-decision). Finish the [size study](rev2-size.md) first. This run uses the original panel file, which includes timing information.

```sh
pass_test() {
  "$P" -B -m benchmarks.reporting.rev2_passes "$@" --work "$W"
}
pass_test plan
PASSES_PLAN="174d927dbbfd3103da62467c8e2713bbf965b7a83c48994141d70ffd8b5bc093"
pass_test games --plan-sha256 "$PASSES_PLAN"
pass_test panels --plan-sha256 "$PASSES_PLAN"
```

The games and panel jobs use separate directories on the SSD. A `STOP` file under `v63/passes` interrupts them. Repeating the same command checks completed match blocks and panel records before reuse.

For the [timing comparison](../../benchmarks/reporting/rev2_pass_timing.py), run after other compute jobs finish. Use the existing 384 boards with one board per network call. Warm each player on 32 boards and alternate execution order across three shuffled repeats per seed. Time the full decision including encoding, legal move selection and synchronization. Compare each tested depth with its own two-pass measurement. Rotate the order of comparisons between the three seeds. Report median and 95th percentile decision times on this machine.

```sh
"$P" -B -m benchmarks.reporting.rev2_pass_timing --work "$W" --plan-sha256 "$PASSES_PLAN"
```

## Does training with a third pass change the answer?

The early 1M trial used smaller batches and a shorter warmup. This [new test](../../benchmarks/results/v63-third-plan.json) trains Blunder and Book with three passes for the entire 1M schedule. Each starts from the exact initial weights of its [two-pass control](rev2-size.md#compare-all-three-sizes-after-a-short-schedule). Both arms use the same 1M boards, optimizer, shuffle, batch size of 512, 256 warmup steps, 1,954 updates and seed 6231 on Metal.

Play 640 games per size on the 320 openings used above. Compare the same public puzzles, ordinary boards and development endings. Record training time separately. The two arms have identical parameter counts, and the third pass increases computation. This is a single-seed test at a short budget. It cannot measure how a third pass would perform after 10M visits.

Complete the two-pass fits first. Use the [frozen contract](rev2-confirmation.md#preview-the-decision) and the original [1M plan](../../benchmarks/results/v63-short-plan.json).

```sh
third_trial() {
  "$P" -B -m benchmarks.training.rev2_third "$@" \
    --work "$W" --contract "$F/contract.json" --contract-sha256 "$PIN"
}
third_trial plan
THIRD_PLAN="988c4ec4a48356f1c4a9439bc4173ad7e4f4f4f42be53013f0bc82d83da6aae0"
third_trial fit --plan-sha256 "$THIRD_PLAN"
third_trial grade --plan-sha256 "$THIRD_PLAN"
```

## What if two moves look equally good?

The [first comparison](../results/rev2-passes.md) found that an extra pass gained hundreds of puzzle solutions while losing more. A practical rule must choose its depth without seeing the correct answer. In this development check, use the third pass only when the best legal move at two passes has **less than twice** the probability of the runner-up. Resolve exact ties by legal move order. A forced move never needs the additional pass. Use the same rule at every turn of each line, at both sizes and for all three seeds. As a separate comparison, take the mean of the two sets of logits before choosing a move.

For each decision the [evaluator](../../benchmarks/reporting/rev2_uncertain.py) reads the policy at two and three passes along the same sequence of board updates. It computes both results on every board for comparison. The number of close calls describes the potential frequency of an extra pass, without timing a conditional implementation.

Reproduce both fixed-depth scores first. On each size compare complete public puzzle solutions and ordinary move agreement with the usual two passes. Count newly solved and newly missed cases. Keep the three fits together in 20,000 bootstrap draws over cases. Require better complete solutions at both sizes with lower bounds above zero, and no loss of ordinary move agreement, before testing a rule in games. These are exploratory comparisons on familiar cases.

```sh
"$P" -B -m benchmarks.reporting.rev2_uncertain --work "$W"
```
