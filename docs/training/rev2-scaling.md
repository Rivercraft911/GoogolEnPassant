# How much training for a sub-million chess player?

**Compare a 180M-position run with a 540M-visit run over the same 180M positions.** First measure the value of replay at a smaller budget. These are proposed scale experiments. The current [two-size comparison](../results/rev2-replication.md) uses 10M visits per fit and the next [longer Book test](rev2-release-budget.md) uses 30M.

A **position** is a board and the labels for that decision. A **visit** is one presentation of that row to the optimizer. A new training seed repeats the experiment from scratch. A hundred million visits spread across twenty fits of 5M each produce twenty players with 5M visits each.

## Why the language-model rule gives the wrong unit

[Hoffmann et al.](https://arxiv.org/pdf/2203.15556#page=9) studied how to spend a fixed training compute budget across model size and text length. Chinchilla's 70B parameters and 1.4T tokens give the familiar 20 tokens per parameter. Our parameter ceiling changes the question. We want the strongest model that fits at inference, even when more training would favor a larger model under a fixed compute budget.

| Ordinary Echo | Parameters | At 20 text tokens per weight | Board visits per weight at 10M | At 180M | At 540M |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blunder | 469,142 | 9.38M | 21.3 | 383.7 | 1,151.0 |
| Book | 982,214 | 19.64M | 10.2 | 183.3 | 549.8 |

The third column illustrates the arithmetic only. Echo reads 64 squares together, applies shared layers twice, then learns a distribution over legal moves and a value for that position. Counting 64 independent text predictions per board would overstate the supervision. Counting the policy as one language token has no experimental justification either. The 28 extra depth weights have negligible effect on these ratios.

## What chess experiments tell us

| Evidence | Training exposure | Finding |
| --- | --- | --- |
| [Book and Blunder](../results/rev2-size.md) | Three seeds each at 1M, 5M and 10M | Book scored 58.33% against Blunder at 10M. Both gained over eight points against Pawn from 5M to 10M. The difference in those gains was +0.35 points (95% interval −4.96 to +5.88). |
| [Book with depth mixing](../results/rev2-replication.md#did-book-improve-after-5m) | 5M and 10M snapshots of one schedule | The final player scored 59.64% against its own midpoint. Against L1-long the score rose from 26.30% to 35.03%. |
| [Pawn](https://huggingface.co/d3xvn/pawn#training) | 60M and 180M, then 70M additional positions | Public puzzle accuracy rose from 71.9% to 74.6%. The lower-rate continuation reached 74.2%. More data and a new schedule changed together. |
| [L1-long](https://github.com/KilroyHere/chess-nn/blob/main/experiments/goal150/LEDGER.md#l1-long-finished-2026-12-12-0823-utc-183-h-127b-positions--5-passes) | 254M positions, three passes for 762M visits or five for 1.27B | In the authors' engine matches the two extra passes added four rating points, inside the uncertainty of the test. |
| [DeepMind ChessBench](https://arxiv.org/pdf/2402.04494#page=7) | 10K, 100K and 1M games in the scaling test | More data improved puzzle performance across sizes. The main action-value approach learns separately about legal actions. |

Each comparison uses its own opponents and training recipe. The older [Blunder and Book releases](../results/v27-scale.md) saw 61M and 30M positions, respectively. None of these studies establishes a data threshold for grandmaster play.

## Convert boards to games

The [existing archive](../datasets/reserve.md) comes from submitted analyses. It lacks a one-to-one mapping back to source games. For future game collection, divide the desired **fresh** examples by the average number of retained boards per game after filtering. Replaying the same examples costs optimizer time without adding games.

[ChessBench Table A1](https://arxiv.org/pdf/2402.04494#page=15) lists 527,633,465 move-imitation records from 10M games, about 52.76 per game. Its 15.3B action-value records include many possible actions from the same board. The ten-board scenario below illustrates more aggressive sampling. Actual yield depends on duplicate removal, move selection and whether both colors contribute.

| Fresh positions | Games at 52.76 retained | Games at 10 retained | Three visits per position |
| ---: | ---: | ---: | ---: |
| 10M | 190K | 1M | 30M |
| 30M | 569K | 3M | 90M |
| 60M | 1.14M | 6M | 180M |
| 180M | 3.41M | 18M | 540M |
| 254M | 4.81M | 25.4M | 762M |

The [V44 audit](../datasets/quality.md#v44-check-the-existing-200m) left 198,188,257 candidate positions out of 200M. The [SSD recheck](../../benchmarks/results/v63-scale-supply.json) verified all 400 training archives and the mask. The [new index](../datasets/rev2-supply.md#selection-for-a-180m-run) accounts for the [288 evaluation openings](../datasets/rev2-scale-openings.md) and their one-move neighbors. It selects 180M of 197,454,283 eligible rows in a fixed order. The Mac can prepare the teacher labels once for reuse across seeds and both sizes.

The [coverage check](../datasets/rev2-supply.md) counted 31.06M positions with 12 pieces or fewer in the 180M selection. Among them, 6.69M had different archive scores for two moves. This distinction matters when scaling a loss that needs direct comparisons between moves.

The [storage check](../datasets/rev2-supply.md#how-much-space-do-teacher-labels-take) puts a reusable 180M training cache near 34 GB compressed, down from 156 GB raw. Replaying the data three times still requires one copy. The estimate covers local training inputs only. Upload and decompression time need to be measured before committing to a larger GPU run.

## A local test of the value of fresh examples

The [completed comparison](../results/rev2-scaling.md) found no clear head-to-head advantage and a small puzzle benefit for fresh examples.

We can answer a smaller version of the replay question with the existing Blunder runs. Save the full optimizer and network state at the 5M midpoint of each 10M blend fit, seeds 6211–6213. Keep the ordinary 10M fit unchanged. In a separate directory, restart from that same midpoint. Use the original first ten 500K shards a second time with new permutations. Use the same permutation indices, batch size and learning rates as the fresh second half. The additional work across three seeds is 15M visits. This study comes after the planned tests in the local compute queue.

Compare the fresh 10M player directly to the player trained twice on 5M using the 320-family development book. Play both colors. Check both versions against the released Pawn and L1-long on the 96-start development book named `final`. Average seeds and colors before resampling four-ply opening families. Keep incomplete games as score bounds. Report losses and complete puzzle lines as descriptive checks. Keep every game in this study out of the sealed grade.

A lower 95% bound above 50% for fresh data would favor seeking new positions at this budget. An interval that includes 50% leaves the question open. This test cannot establish that a third pass helps at 180M or compare the cost of teacher labels on new and reused boards.

The [replay trainer](../../benchmarks/training/rev2_revisit.py) reads the original weights, optimizer counters and moments from the midpoint. Use the [confirmation environment](rev2-confirmation.md#preview-the-decision) and the original contract hash. Run capture alongside the original fits because the main trainer rotates its last two states. The second command needs all three completed parents. It reads the first ten files again without changing the source manifest. Each visit is listed in the separate result.

```sh
"$P" -B -m benchmarks.training.rev2_revisit --stage capture --wait \
  --work "$W" --contract "$F/contract.json" --contract-sha256 "$PIN"
"$P" -B -m benchmarks.training.rev2_revisit --stage fit \
  --work "$W" --contract "$F/contract.json" --contract-sha256 "$PIN"
"$P" -B -m benchmarks.reporting.rev2_revisit --stage all \
  --work "$W" --contract "$F/contract.json" --contract-sha256 "$PIN"
```

The CPU comparison uses 1,920 direct games and 2,304 against common opponents. It includes the familiar 10,000 complete puzzle lines and two development endgame panels. It rechecks the original three candidate fits, verifies their shared prefix with each continuation, and pairs results by opening or case. All outputs stay in `v63/revisit/$PIN` on the SSD.

## Prepare the 30M comparison on the SSD

Use the [verified index](../datasets/rev2-supply.md#selection-for-a-180m-run) and the same environment as above. These commands prepare labels and a training plan locally. They do not train either player, upload files or request a GPU.

The first 30M rows are [distinct even under reflection and color reversal](../datasets/rev2-supply.md#how-many-examples-are-distinct). They include 2,676,772 positions from the confirmation set. Both arms must start from the same new initialization. Loading the existing 10M weights would mix repeated examples into the fresh arm.

```sh
INDEX=ee67b8376b95027c3fa1f6abdd7311309d9fce4efefe1fc458feac7d4ad519f1
CACHE="$W/v63/scale-cache"
prepare_scale_cache() {
    "$P" -B -m benchmarks.data.rev2_scale_cache --work "$W" --pool "$W/v63/scale-holdout" \
      --summary-sha256 "$INDEX" --device metal "$@"
}
prepare_scale_cache --blocks 1
```

Record the printed digest as `FIRST`. Check the pilot with `prepare_scale_cache --blocks 1 --verify "$FIRST"`. The audit reassembles all source rows, checks every label for legal support and unit mass, then runs L1-long again on 256 evenly spaced rows per block. It requires identical top choices and a maximum probability difference of 0.00001. A later build reuses checked files in order. A `STOP` file in the cache directory interrupts the job between batches.

The cache also contains a 4.48 MB development panel for checking move quality. It reproduces the exact file used for the 10M Book worker. Before accepting the file, compare all five arrays with the local source and check the file digest. The original positions in FEN text, row numbers, source identifiers and evaluation openings stay on the SSD.

After the pilot, run `prepare_scale_cache --blocks 60` and record the new digest as `MANIFEST`. Use the original printed digest in the audit. Save its receipt digest with the plan.

```sh
prepare_scale_cache --blocks 60 --verify "${MANIFEST:?set the 60-block digest}"
RECEIPT=$(shasum -a 256 "$CACHE/verified60-metal.json" | cut -d ' ' -f 1)
for SEED in 7101 7102
do
    "$P" -B -m benchmarks.training.rev2_scale_pair --work "$W" --device metal \
      --selection "$INDEX" --manifest "$MANIFEST" --receipt "$RECEIPT" \
      --size book --seed "$SEED" --out "$CACHE/book-$SEED.json"
done
```

The [comparison plan](../../benchmarks/training/rev2_scale_pair.py) checks all 60 files against the manifest. Both players use the same first 20 blocks. One continues through the next 40. The other revisits the first 20 twice. The visit number determines the within-block shuffle for both arms. Each model sees 30M boards in 58,620 optimizer steps, including one 288-row tail per block. Both use one continuous learning-rate schedule with 256 warmup steps. Each seed needs its own plan. The old 10M GPU worker expects a different file layout and time limit. Test the new input path and checkpoint recovery before booking a full run.

## Check the optimizer before a long run

The [restart test](../../benchmarks/training/rev2_scale_resume.py) uses a real block, seed 7101 and the 58,620-step learning-rate schedule. It performs two updates of 512 boards and one of 288, then saves and reloads the network and optimizer. Both sets of tensors, both optimizer counters and the next 512 policy and value outputs must agree exactly. Continue both copies over the same 1,312 new rows. For each of the three updates, use the [earlier CUDA test](../../benchmarks/training/rev2_accel.py)'s loss tolerances of 0.002 absolute and 0.002 relative. The temporary models are discarded.

On the M4 Pro, [Book](../../benchmarks/results/v63-scale-resume-10m-book.json) and [Blunder](../../benchmarks/results/v63-scale-resume-10m-blunder.json) passed using the first 500K file from the original 10M. Their largest loss differences after restarting were 0.00000477 and 0.00000072 respectively. These differences matter when testing a restart. Even two uninterrupted jobs on Metal produced different final weights in a small synthetic trial. Test exact equality at the split, then compare the numerical results of subsequent updates. Longer runs need independent replications.

Use a new output path for each check. Run both sizes on the Mac. For the proposed Book rental, repeat the Book check with the audited compressed block on the actual GPU before starting a full fit. This test exercises the initial warmup. Also check the behavior after interruption at a full block boundary.

```sh
FIRST_BLOCK=cc4acf9d87185e990bf66377f1a2a9d937636255ae45f5e02eb1823535322d0f
for SIZE in book blunder
do
    "$P" -B -m benchmarks.training.rev2_scale_resume --work "$W" \
      --size "$SIZE" --seed 7101 --device gpu --block "$W/v61/data/shard00.npz" \
      --sha256 "$FIRST_BLOCK" --out "$W/v63/check/scale-resume-10m-$SIZE-7101-gpu.json"
done
```

## Proposed decision order

1. **Test replay at 30M visits.** Both sizes [passed at 10M](../results/rev2-confirmation.md). Give Book 30M fresh boards or three passes over the first 10M. Match initialization, batch, update count, warmup and decay. Shuffle within each pass. Use identical first-pass examples and test both colors on new starts. If replay falls behind, prioritize new positions. The [first proposed rental](rev2-budget.md) covers one seed.
2. **Keep a separate 30M release comparison.** A fair match with V1 Book on its original training order requires a different fit. The two 30M experiments answer different questions and require separate budgets.
3. **Run a 60M checkpoint and a 180M endpoint** for a selected sub-million recipe. Measure 30M, 60M, 120M and 180M against the same opponents. Match Pawn's number of visits and report any difference in teacher cost. Intermediate checkpoints in a long schedule are still learning.
4. **If the replay test supports it, try 540M visits.** Keep a separate 180M endpoint with its own decay. For a fair comparison, branch before the short schedule decays or train the longer schedule independently. Save 180M, 360M and 540M snapshots. The 180M checkpoint of a longer schedule and a finished 180M run answer different questions.
5. **Judge the ceiling independently.** Keep L1-long as an opponent, including decisions where our player disagrees. Measure long puzzles, conversion and draws on fresh cases. Establish any rating claim on independently calibrated opponents at a specified time control. A fit to teacher predictions alone cannot establish that the student has surpassed its teacher.
