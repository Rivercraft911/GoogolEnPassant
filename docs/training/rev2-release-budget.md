# Testing the frozen recipe at release scale

These single-seed experiments follow the six 10M confirmation pairs. Holy Hell compares two fresh models after 1M boards. The separate 30M Book comparison with the V1 release is on hold. Its reserved evaluation remains sealed. The [pretraining proposal](rev2-scaling.md#proposed-decision-order) uses a different training pool and evaluation plan. [Original protocol](rev2.md#can-the-recipe-reach-a-release-budget)

From the checkout, set `PIN` to the original hash printed when writing the confirmation freeze. Use the same contract directory if it differs from the default below. Each command previews its stage unless it includes `--execute`. Outputs live under `work/v63/release-budget/$PIN/`. The fit uses the frozen variant, policy blend, schedule and any auxiliary regret objective. [Freeze procedure](rev2-confirmation.md)

```sh
export PYTHONPATH="$PWD/../work/v63/deps:$PWD/src:$PWD"
export TMPDIR="$PWD/../work/tmp"
W="$PWD/../work"
P="$W/.venv/bin/python"
F="$W/v63/confirmation"
budget() {
  "$P" -B -m benchmarks.training.rev2_release_budget "$@" \
    --work "$W" --contract "$F/contract.json" --contract-sha256 "${PIN:?set the original freeze hash}"
}
budget holy-fit
budget book-fit
```

## Holy Hell at 1M

```sh
budget holy-fit --execute --device metal
budget holy-grade --execute
```

Seed 6231, batch 512 and 256 warmup updates give 1,954 updates per arm. The archive control uses ordinary two-pass Echo. Both arms use the first two 500K shards in the same order. The fit checks the common initial tensors and inference-weight limit before either optimizer starts. BT4 uses the first two cached shards in the frozen 10M manifest. For a fade schedule the teacher share uses the 1M horizon.

The [completed fits](../results/rev2-size.md#does-the-training-recipe-transfer-to-holy-hell) used 9,882,134 parameters each. The archive control took 2,550 seconds of updates and the 80/20 L1-long blend took 2,330. We paused between fits to recharge. The runner verified the completed control on restart. These times exclude charging and evaluation and were measured under different system loads.

The CPU grade records update throughput, archive loss and agreement, the two training curves, public puzzle first moves and complete lines, and both colors on all 128 development starts. `holy-grade.json` includes capped-game score bounds and intervals over openings and four-ply families. Puzzle results use 10,000 familiar public cases. Model initialization on CPU has been checked at both sizes for Echo, feedback, reinject, depth_mix, endpoints and registers, including the removable regret head. Holy Hell spans 9,882,134–9,886,486 inference weights for these six. Other supported variants must satisfy the same common-tensor and parameter checks.

## Book at 30M

These instructions preserve the original release comparison for a separate decision. The first 10M labels already exist. We stopped before preparing the remaining 20M rows or training the 30M model.

```sh
budget book-check --execute --device metal
budget book-source --execute
```

The first command reconstructs seed 2701 with the original Book constructor on the target device. It reproduces 60 order hashes from the V27 shuffle `[27000, shard_index]`, checks the V61 reconstruction, V27 config, source code, 60 checkpoint records and final released weights. The V27 sidecars record step counts and horizons. The order hashes come from the pinned code and seed. The V27 horizon changed at step 9,770, before the shorter schedule's decay at step 43,965. The full fit rechecks these facts and verifies the recorded order at all 60 boundaries.

The source stage compares every archived training field in the existing 10M prefix to the original V27 rows. It hard-links the prefix, then reconstructs the next 40 half-million-board shards from the verified V27 segment plan, V7 archives and material masks. Each shard must pass the existing protected-placement check. For L1 recipes, use `budget book-source --execute --device metal` to score the required rows on the Mac GPU. A constant teacher share needs 20M additional L1 rows. Fading needs 12.5M because its final 7.5M rows use zero teacher weight. For BT4 and archive recipes the CPU stage writes just the archive fields in the extension. All cache hard links require files on the same volume.

For a BT4 nominee, first estimate local teacher time. This uses a warm batch of 128 frozen rows and checks parity with the cached distribution. Allow additional time for full-shard input validation, writing, hash checks and thermal effects.

```sh
budget book-label-rate --execute
```

When the estimate fits the available time, extend the cache on local CPU. The generator reuses the frozen 20 label files, checks the same export and produces exactly 40 new files. A completed 60-shard cache on the SSD can also be imported by supplying its manifest and original hash. It must bind to the exact archive-file digests from `book-source` and preserve the frozen label prefix byte for byte. The existing external-label reader requires a complete 60-shard manifest even for a fading BT4 recipe. Choose one of these two commands for BT4 only.

```sh
budget book-labels --execute
budget book-labels --execute --existing-labels "$LABELS30" --existing-labels-sha256 "$LABELS30_SHA"
```

Allow enough time for the whole fit. Book uses batch 512, 256 warmup updates, distinct initialization and order seeds, and 58,620 updates. Its inference parameter count can differ from the 982,214 in the published Book. All six sprint variants fit under one million inference weights. The current and historical Book training environments use MLX 0.32.5. Store the run under the original freeze to preserve the data and objective receipts.

```sh
budget book-fit --execute --device metal
```

Schedule the following CPU stages when ready to use the reserved evaluation sets. `book-games.json` reports 1,024 games against the release on 512 reserved starts and 512 games each against Pawn and L1-long on 256 separate transfer starts. `book-panels.json` compares complete puzzle lines (8,192 cases), wins converted (1,024) and draws saved (1,024). It replays the stored moves before pairing outcomes by case. It reports 95% intervals and the original regression margins of one, two and two percentage points. Intervals condition on this one fit.

```sh
budget book-games --execute
budget book-panels --execute
```

## Resource estimates and recovery

| Local work | Historical timing or incremental storage |
| --- | --- |
| Holy Hell, two 1M fits | About 60 minutes of updates at V27 Echo's 30.2 minutes per fit |
| Book, one 30M fit | V27 Book took 11,321 seconds of updates, about 3.14 hours |
| Additional 20M archive rows | About 10.9 GB for archive fields, 14.9 GB with fading L1, or 17.3 GB with constant L1 |
| Additional 20M BT4 targets | About 2.4 GB at 30 legal moves per board. Estimate teacher hours as 20M divided by measured boards per second and by 3,600 |

These are historical update times. Current architecture, hardware load, evaluation, optimizer checkpoints, source validation and labeling add different costs. The reports separate update seconds from source label timings. Cached BT4 shard times include writing and validation and can describe a different backend from the local extension. Budget additional SSD space for optimizer states and temporary files.

A process holds a lock on its output directory. Metal stages also take the shared Mac trainer lock. With `work/v63/control/STOP` or the run directory's `STOP` present, fitting and labeling stop at their next check. Completed training and label shards survive interruption. A match or guardrail panel checks for stop between matchups or players. To interrupt earlier, stop the process. The existing match runner verifies saved blocks on retry. Rerun the same command after clearing the stop signal.
