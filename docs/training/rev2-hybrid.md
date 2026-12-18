# Rev 2 development after the teacher check

**Next decision.** Run the local forecast comparison while a ten-minute GPU pilot measures actual label and training speeds. Inspect the pilot before paying for any cache. Only then prepare the first 5M labels and test whether Blunder learns the advantage. The larger architecture sweep depends on those games.

[Teacher result](../results/rev2-teacher.md) · [Local studies](../../benchmarks/training/rev2_study.py) · [GPU calibration](../../benchmarks/training/rev2_hybrid.py) · [Final criteria](rev2.md#what-qualifies)

## What the new players learn

Both experiments export ordinary two-pass Echo. Each decision takes one network call with no search or evaluation of successor boards. The exported control has 469,142 weights in Blunder and 982,214 in Book.

| Experiment | Training signal | Matched controls |
| --- | --- | --- |
| [Move regret](../../benchmarks/training/rev2_regret.py) | Predict the gap between each scored move and the best observed score on its board. Add 0.25 times the mean eligible-board loss. Keep 33 extra weights only during fitting and resume. | Same student with no extra loss, and the same loss after shuffling observed gaps within each board. |
| [Two-ply forecast](../../benchmarks/training/rev2_future.py) | From the proposed move, predict the change in value and the remaining change in the frozen value network's 32 features after a reply. Fold the scalar correction into the existing scorer. | Predict only the scalar, shuffle the feature targets while preserving the scalar and live branch count, and compare with the frozen parent. |

Regret is relative to the archive. Of the first 5M boards, 2,946,009 have one scored move, 253,568 have multiple tied scores and 1,800,423 have distinct scores. Ignore single-score positions and unknown actions in the extra loss. Include tied comparisons. The ordinary policy and value losses continue on every board.

The [forecast examples](../../benchmarks/data/rev2_future.py) come from existing paired continuations. Five training games overlapped development branches. After exclusion, each size has 4,091 training decisions and 512 development decisions. Each decision has two proposals against two opponents. The 972 training and 107 development branches that end within two plies receive exact scalar scores and no invented future features. Use frozen release Blunder at 61M or Book at 30M. Train the judge and a temporary 32 by 32 projection for one pass with FP32 Adam, batch 64, rate 0.00003 and shuffles 6331 and 6332. These shuffles share a parent. A successful adaptation still needs a scalable data source and a from-scratch test.

## How to decide

1. **Teacher transfer.** Start with Blunder. Compare BT4 against L1-long on identical 5M rows. Both use 80% teacher policy, 20% archive policy and the same archive value. Train on the same backend with fresh seeds 6341 and 6342, batch 512, 256 warmup updates, Muon, BF16 and 9,770 updates. Keep 1M and 3M checkpoints for learning curves. Play both seeds against each other, L1-long and the unrelated Pawn. Compare gains against each shared rival within seed and opening. Look for a direct win that repeats across seeds and a gain against Pawn before expanding BT4. A wide interval calls for more independent games.
2. **Test the objectives separately.** Require regret to beat both controls in unrestricted games. Compare the feature forecast directly to scalar, shuffled and frozen players. Examine whether improvements survive against the frozen parent. A lower training loss or better play restricted to the two proposals cannot qualify an objective. Keep the cost of all extra labels visible.
3. **Scale only the shortlist.** If the teacher transfers, test [six designs](rev2-sprint.md#prepare-before-renting-gpus) under one fixed 80/20 target and two seeds through 5M. Compare pure teacher separately. If testing a taper, include a constant blend matched to its mean. Match each control on the same backend. Retest the selected architecture and objective together on fresh 10M seed pairs in Blunder and Book. Keep the second development book reserved for this replication. The broader sweep remains a proposal. The old L1 sprint is a separate experiment.

The [new books](../../benchmarks/data/rev2_families.py) reuse only lines from the two unused V62 development sets. Those sets shared 24 four-ply families affecting 91 of the 128 second-set starts. V63 keeps complete families together. Each book has 48 realistic, 16 balanced and 32 chaotic starts. This leaves 49 and 50 distinct four-ply groups with at most eight starts each. The books share no such group, branch or start. Neither book has a ten-ply branch or start in the 10M training rows under reflection or color reversal. Average colors and seeds before resampling families. Preserve the full range of capped outcomes. Each two-seed pairing has 384 games.

**Qualification remains sealed.** Freeze one recipe, then apply the [original three-seed protocol](rev2.md#what-qualifies) at both sizes. It requires at least 55% against the matched archive baseline, a lower 95% endpoint above 50%, a majority of winning seed pairs and the puzzle and endgame guardrails. A teacher result or development score cannot clear this requirement.

## Timing and spend

The [offline-first pilot](../../benchmarks/training/rev2_modal.py) requests at most one A100 40 GB, one H100 and one B200, each with two CPU cores and 16 GiB, and one two-core, 4 GiB CPU grader. At the [listed rates](https://modal.com/pricing), ten minutes of those resources costs about **$2.46**. Cold starts, transfers and billing overhead can vary. The pilot produces a report and stops.

* The Mac checked the FP16 and FP32 BT4 exports on 128 archive boards, including 32 castling and 32 en passant examples. Every favorite matched. Mean total variation was 0.00056, maximum 0.00378. The teacher file round trip preserved all other targets. Local student references agreed at FP32 and BF16. The packaged CPU worker replayed all 64 reference games exactly. These checks still need to pass on the rented machines.
* Each GPU must verify both student sizes, generate one full 500K BT4 shard, and compare the saved probabilities to the CPU reference. Allow at most two changed favorites, 0.01 mean total variation and 0.06 maximum. Test optimizer reload, the short final batch and the six design timings. Measure complete 500K Echo fits for both sizes and 125K for regret. Timing checkpoints are disposable. A changed CPU replay blocks the recommendation.
* The [cost calculation](../../benchmarks/reporting/rev2_hybrid.py) includes a $4 reserve and 10% time margin. It prices 10M labels, 60M Blunder architecture examples, 10M pure-teacher examples, 20M optional regret examples and 40M Book examples. Mac matches and Mac fits cost no Modal time. Moving both regret controls to the Mac removes the 20M paid examples. The first 5M teacher comparison on the Mac includes four fits, about 76 to 110 minutes of updates using the previous 5M timings. Extra input checks, labeling and games are additional.
* As a sensitivity example, assume an H100 processes 5,000 teacher rows, 10,000 Blunder rows and 6,000 Book rows per second, all designs run at Echo speed, and setup takes 0.5 seconds. The full proposal is about $30.92 with the regret controls on Modal or $28.15 with them on the Mac. These are illustrative rates. Recompute after the pilot. No schedule or price is guaranteed.

## Offline reproduction

Use the SSD layout in the [teacher procedure](rev2-teacher.md) with ONNX Runtime 1.23.2, Modal SDK 1.6.4 and the [sprint environment](rev2-sprint.md#reproduce-the-local-checks). Keep the optional packages and temporary files on the external drive. From the repository root, these commands leave student training and paid work off.

```sh
export PYTHONPATH="$PWD/../work/v63/deps:$PWD/../work/v62/sdk:$PWD/src:$PWD"
export TMPDIR="$PWD/../work/tmp"
W=../work
V=$W/v63
P=$W/.venv/bin/python
"$P" -B -m benchmarks.data.rev2_families --work "$W"
for size in blunder book
do
    "$P" -B -m benchmarks.data.rev2_future --work "$W" --release ../releases/v1.0.0 \
        --size "$size" --out "$V/future/$size"
    for study in forecast teacher regret
    do
        "$P" -B -m benchmarks.training.rev2_study --work "$W" --size "$size" --study "$study"
    done
done
"$P" -B -m benchmarks.training.rev2_modal --work "$W" --stage hybrid-pilot
"$P" -B -m benchmarks.training.rev2_labeling --work "$W"
```

The pilot stages 12 files totaling 576 MB. The label job stages the ten compressed shards, their manifest and the teacher, 1.312 GB total. The [label controller](../../benchmarks/training/rev2_labeling.py) checks the same worker source, teacher, GPU report and CPU replay. It returns each chunk to the SSD, verifies legal probabilities and hashes, and publishes the manifest only after all ten pass. An interruption can reuse verified chunks. An unfinished time reservation is charged in full on resume. The 5M manifest is deliberately separate from any later extension.

**Explicit operations.** For a paid pilot, add `--execute --out "$V/pilot"` to the hybrid pilot command. Review its result first. Pass `--pilot "$V/pilot"` to the label command for a new offline estimate. Adding `--execute` to that label command rents the chosen device for the first cache. The study command accepts `--execute fit` or `--execute matches` separately. The teacher and regret studies require `work/v63/labels/5m/bt4.json` and share the matched BT4 control. Start with Blunder. Use `work/v63/control/STOP` to stop at the next check. Keep the client connected during a paid run. Never mix earlier L1 sprint results with the new pilot.
