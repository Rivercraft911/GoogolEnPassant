# Faster experiments on one Mac

The efficient place to try lots of ideas is the **last choice between two legal moves**. Freeze a trained EchoWorkspace, compute the board once and train 30 independent ways to choose between its top two moves. This tests the readout. Changes to the board encoder still require a separate training run.

## What was timed

| Seed 701 on M4 Pro | Seconds for 30 heads |
| --- | ---: |
| Previous trainer, 15 consecutive pairs | 244.59 |
| Shared pass before the comparison | 8.24 |
| Shared pass after the comparison | 9.26 |
| Mean shared time | **8.75** |

**27.95× faster for this stage.** Each path used the same frozen student trained on 500k positions, the same 65,536 cached training examples and targets, 512 updates in batches of 128, and saved all 30 full models. Timings include fitting, export and checks, after a 512-row warmup. The previous trainer checks each file against the source during export. We checked the batched files against all original weights after timing. The Mac had other jobs running, so treat the ratio as approximate.

Building the frozen board representations, labeling data with the teacher, training the original student and evaluating the results fall outside the timed region. For a new model the CLI computes board representations while training. The 8.75 seconds applies to an already encoded batch of experiments. [Measurements and paired checks](../../benchmarks/results/v15-speed.json)

## How it works

The frozen scorer and both [Duel](../results/duel.md) comparisons use the same square vectors. We compute those move scores and the shared inputs to the two comparisons once per board. Each comparison has a 15-row table of gates and scores. Gradients are clipped separately and every row gets independent Adam moments. The full player still has 471,006 parameters at inference. Only one 512-weight head is needed for a game.

The grid crosses a first-read control and a latent reread with five teacher fractions (0%, 25%, 50%, 75%, 100%) and three penalties on the squared score correction (0, 0.05, 0.25). A penalty encourages the player to leave the original ranking alone when evidence is weak. Even with 0% teacher targets in the final step, the frozen student has already received distillation.

## Did the faster fits change any moves?

On seed 701, 27 of 30 heads matched their independently fitted weights exactly. The largest difference in the other three was below 0.00000066. All 30 made identical choices on 32,768 development boards and 23,251 public puzzle turns each. That is 1,680,570 matched choices on the same set of positions.

We trained and evaluated the same 30 settings on three frozen students, one each from seeds 701, 702 and 703, for 90 fits. Evaluating all 30 together took 45–52 seconds per seed after input preparation. For every seed the original distilled reference and both previously trained controls reproduced the archived choices.

The most promising overall puzzle result used a latent reread, 25% teacher targets and a 0.05 penalty. Changes below are relative to the frozen distilled reference.

| Seed | Complete lines / 10,000 | 1600+ / 3,778 | Ordinary engine hits / 32,768 |
| --- | ---: | ---: | ---: |
| 701 | +17 | +2 | +9 |
| 702 | +48 | −2 | +11 |
| 703 | +52 | +5 | −2 |

This was the best mean puzzle result among 30 settings on the same public data. No setting improved both ordinary agreement and hard lines on every seed. Keep this candidate experimental until it repeats on new data and in games.

## Run on the SSD

From the installed checkout, point the variables below at a frozen distilled EchoWorkspace checkpoint, a Pawn teacher, one training shard, development positions, the public puzzle CSV and an experiment directory. Use separate paths for the cache and trusted digest pins.

```sh
python -m benchmarks.training.pair_sweep --base "$STUDENT" --teacher "$TEACHER" \
  --shard "$TRAIN_SHARD" --out "$SSD_RUN/grid"

python -m benchmarks.evaluation.evaluate_sweep --base "$STUDENT" --directory "$SSD_RUN/grid" \
  --dev "$DEV" --puzzles "$PUZZLES" --cache "$SSD_RUN/puzzles" \
  --pins "$SSD_RUN/pins" --out "$SSD_RUN/metrics.json"
```

The first command takes a deterministic 65,536-row sample from one 500k shard. Pass `--smoke` for a 16-row CPU check. To reuse already computed, verified training features, call `pair_sweep.fit` with `encoded=True` and the matching 64 × 96 square vectors. Keep the student, data order, legal moves and teacher distributions pinned together. Changing the encoder invalidates those vectors.

The grid directory contains a small weights file and a manifest. Load it into `Margins(len(GRID))` and call `heads.export(student_path, route, index)` to materialize one standalone player. Use `duel-flat` for the first read and `duel` for the latent read.

## Where else time went

* **Puzzle preparation and grading.** A verified 880 KB cache stores the 23,251 solver turns in legal move order. Indexing the expected answers happens outside the network. With a scripted player, the old path took 16.50 seconds and the median warm path took 0.33 seconds over five runs. The one-time build took 25.23 seconds. All 10,000 flags matched, including a separate test selecting alternative mates on 152 turns. Neural inference is extra.
* **Full training.** Expanding the relative attention templates early changed throughput by +4.3%, +2.2%, −6.8% and +16.7% across four paired blocks. This was noisy and the weights drifted. We kept the original calculation. Across simultaneous local training jobs the hour to 17:57 CST on December 16 averaged 3,825 training visits per second. Each model’s use of a board counts as one visit.
* **Screening.** A historical replay that kept three of seven players at 500k, two at 1M and one at 2M would have retained the best 5M player by ordinary development agreement using 10M of 35M total visits. Among the three small contenders, eliminating the lowest 500k player would have lost the 1M winner on two of three seeds. Keep close competitors and repeat seeds. We left existing runs in place.

[Back to training](../README.md#training)
