# Do extra passes help at inference?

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
