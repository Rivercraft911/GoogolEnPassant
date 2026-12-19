# Question the teacher after the freeze

Follow the [independent study](rev2.md#how-much-do-we-need-the-teacher) after [freezing one recipe](rev2-confirmation.md). Use its printed contract hash in `PIN`. The runner checks the 10M candidate Blunder at seed 6211, including snapshots and any fleet receipt. It accepts either a BT4 or L1-long student. In both cases L1-long supplies the second proposal and plays the teacher matches. A BT4 student tests whether challenging L1 helps that student.

## Run the CPU stages

Run from the checkout on the SSD. Set `PIN` to the original value. Keep the [confirmation](rev2-confirmation.md) directory, data and released weights in place. Use a separate output directory for this study.

```sh
export PYTHONPATH="$PWD/src:$PWD" TMPDIR="$PWD/../work/tmp"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=../work
F="$W/v63/confirmation"
Q="$W/v63/question"
question_stage() {
    nice -n 15 "$W/.venv/bin/python" -B -u -m benchmarks.training.rev2_question \
        --work "$W" --contract "$F/contract.json" --contract-sha256 "${PIN:?use the freeze hash}" \
        --out "$Q" "$@"
}
question_stage select
question_stage play
question_stage pack
```

Read `outcomes.json` before fitting. Then run the updates, supplemental games and grade as separate operations. Grading requires the complete fleet result for a fleet parent.

```sh
question_stage fit
question_stage matches
question_stage grade
```

Once all three suite grades exist, reproduce the [combined summary](../results/rev2-question.md#did-the-update-make-blunder-stronger). Use the original outcome digest below for the completed experiment. Keep all members of a four-ply opening family together across suites when resampling.

```sh
"$W/.venv/bin/python" -B -m benchmarks.reporting.rev2_question_pool --work "$W" \
  --source ef79330899b07cda7549ba0efcbbdcd71b65d265292cfea4a726706e9d098a07
```

For two CPU lanes, replace the single `play` command with the block below. Wait for both processes before packing. The same pattern works for `matches` and the optional independent replay `verify`. Lanes split whole jobs, so changing the lane count on restart preserves the draws. Each process sets a 550 MiB MLX cache limit. Its working memory is additional.

```sh
question_stage play --lanes 2 --lane 0 & first=$!
question_stage play --lanes 2 --lane 1 & second=$!
wait "$first" && wait "$second"
```

Use `$Q/STOP` or `$W/v63/control/STOP` to request a stop. Rollouts check between model batches, updates check between steps and transfer checks between matchups. Rerun the same stage to resume. Rollouts publish one file per 128 decisions and draw, then independently replay the moves and save a receipt. A missing receipt triggers replay. A changed file fails verification. `question_stage verify` forces all draw replays without generating new moves. The fitter resumes at finished models and matches resume at complete 32-opening blocks.

## Interpret the two tests separately

* **Choosing between two proposals.** The reserved original Blunder pool has 32,768 complete histories to a decision, one per game. Selection checks its original screening hashes and excludes ten-ply branches and roots overlapping the 10M archive or protected placements, including color and file reflections. Additional masks cover the supplemental source pool, forecast pairs, teacher panel and extra development book. Only the two moves enter the comparison. Slots are random. Selection keeps equal groups above and at or below twelve pieces.
* **Paired finishes.** Each choice gets four finishes per V1 rival at temperature 0.65. The frozen student continues its side. Paired moves use the same random stream by game, draw, rival and ply. Any capped or protected branch removes the whole decision. Keep equal counts in the original shuffled order after omissions. In `outcomes.json`, `terminal_4_vs_l1` chooses by the four finishes against one rival, grades against the other and averages both directions. Ties split the choice evenly. `student_vs_l1` always chooses the student. Both report point differences, with 20,000 bootstrap samples of games stratified by material.
* **Unrestricted transfer.** The existing preference fitter checks both greedy choices and fits one pass with Adam at 0.00003 and batch 64. Each of seeds 6241 and 6242 uses one common order for observed outcomes, teacher imitation at the same absolute margin and reversed outcomes. Each suite gets its own JSON report. Read `outcome_l1_minus_parent_l1` alongside the direct scores against L1-long and the parent and the differences against both controls. The intervals keep colors and shuffles together and resample whole four-ply families. Capped games contribute bounds from zero to one. These exploratory results stay outside the 10M grade.

At most 8,192 decisions give 256 draw files and 131,072 continuations. The earlier V61 repeated-finish log averaged 41.86 seconds per 128-decision draw over 96 CPU jobs. At that rate generation alone would take about three hours on one lane. Measure the first few jobs on the actual parent. Allow extra time for replay, six fits of at most 128 steps each and 39 matches of 256 games each. The three suites total 9,984 games.

## A separate late-game check

We chose this rule after inspecting the first 7,034 complete, balanced decisions. Their original rule split ties. We also looked at several minimum margins in that sample. Keeping L1-long on ties looked more promising late in the game. Treat all those observations as exploratory.

Before playing any of the remaining games, fix one check. Take every unused eligible disagreement with at most twelve pieces. There were 4,739 such disagreements, of which 4,096 entered the original selection. Use the other 643 games, including neither the original omissions nor the extra cases removed during balancing. Check against the original selection digest `6e3e24958747a0bfe34fae22121a9a26dcd7c099e2e6b2f8a4840b03f074d7b5` and outcomes digest `ef79330899b07cda7549ba0efcbbdcd71b65d265292cfea4a726706e9d098a07`.

1. Keep the same 6211 student, teacher, rivals, four draws, temperature, game cap, protection masks and paired random streams keyed by game. Exclude a whole decision if any continuation is capped or reaches a protected board. Keep all complete decisions. Do no training on these games.
2. Choose Blunder only if its move earns strictly more total points than L1-long's in four finishes against the first rival. Keep L1-long's move on ties. Measure the difference from always following L1-long against the other rival. Swap rivals and average the two differences within each game.
3. Average over games. Use the 2.5th and 97.5th percentiles from 20,000 resamples of whole games with replacement and NumPy seed 624016. Call the result positive only if the lower endpoint exceeds zero. No alternate margins or subsets count toward this decision.

The held-out games come from the same source pool and players. Success would support using outcome labels on similar late positions. A student must still demonstrate an advantage when playing freely. This extra check cannot change the original 10M result.

### Reproduce the late-game check

After the original outcomes are available, reproduce the selection with the same CPU players and versions. The code checks that all 8,192 earlier decisions, moves and shuffled slots match before taking the complement.

```sh
late_check() {
    "$P" -B -m benchmarks.reporting.rev2_late "$@" \
      --work "$W" --contract "$F/contract.json" --contract-sha256 "$PIN"
}
late_check select
```

Record the printed digest as `UNUSED`. Play and replay the continuations with the same digest. The original case files and players remain untouched.

```sh
late_check play --selection-sha256 "${UNUSED:?use the selection digest}"
late_check grade --selection-sha256 "$UNUSED"
```
