# Faster Rev 2 training on NVIDIA

**Run two Blunder seeds together on one B200.** Two complete 500K fits finished in 35.94 seconds instead of 49.60, then 35.77 instead of 51.87. Throughput rose by 38% and 45%. Each student still ran 977 updates with a batch of 512, a last batch of 288, BF16, Muon and the same 80% BT4 blend. Blunder has 469,142 parameters and Book has 982,214.

[Measurements](../../benchmarks/results/v63-cuda.json) · [Two-process worker](../../benchmarks/training/rev2_dual.py) · [Trainer](../../benchmarks/training/rev2.py) · [Trial order](../training/rev2-live.md)

## What repeated

Each row measures the pair after warming both processes. Time includes reading the training shard, scoring 8,192 development boards and writing checkpoints. It excludes the rental startup, first compilation and network transfer. The repeat used fresh seeds and reversed the order. Within each row, initialization and order matched by seed. Both conditions used four CPU cores and 16 GiB. GPU busy time comes from a 250 ms telemetry sample. It measures how often a kernel was active. Peak compute utilization remains unknown.

| Model and seeds | Serial seconds | Shared seconds | Throughput | GPU busy, serial → shared |
| --- | ---: | ---: | ---: | ---: |
| Blunder 6393–94 | 49.60 | 35.94 | 1.380× | 61% → 92% |
| Blunder 6395–96 | 51.87 | 35.77 | 1.450× | 59% → 93% |
| Book 6393–94 | 55.73 | 46.93 | 1.187× | 72% → 94% |
| Book 6395–96 | 50.20 | 46.37 | 1.083× | 79% → 95% |

The [sharing check](../../benchmarks/training/rev2_cuda_share.py) requires 15% more throughput on both trials, at most 0.01 extra nats of archive move loss and at most one percentage point of lost archive agreement per seed. All eight comparisons met the quality tolerances. No pair had byte-identical final weights. Maximum Blunder loss increase was 0.0073 nats. Book missed the repeat speed threshold. Keep one Book fit per GPU. The throughput evidence covers Echo and one shard. Longer trials of other designs measure how well those savings transfer.

## Other measurements

The [pilot](../../benchmarks/training/rev2_hybrid.py) used two CPU cores per GPU. H100 generated 500K BT4 targets in 69.11 seconds and B200 in 72.11. Blunder trained at 11,373 and 21,505 boards per second, respectively. Book reached 10,849 and 20,287. These rates cover updates alone. Use H100 for labels. B200's selected mode checks losses every 32 steps. The H100 used eight. The A100 failed to return a complete result in its window.

The original FP32 test exceeded its logit tolerance with TF32 enabled. Both successful pilots disabled TF32. After a transport failure, we retrieved the original GPU responses and independently replayed the CPU probe with the packaged worker. All 64 games matched both locally and on Linux. The SSD holds the underlying receipts.

* A [relative-position CUDA kernel](../../benchmarks/training/rev2_cuda_relative.py) with [batched Muon](../../benchmarks/training/rev2_batched_muon.py) cut median warmed update time by 23% in the six-way test. Full fits were inconsistent. Blunder ran 1.425× then 0.983×. Book ran 1.059× then 1.510× but the first fit lost 0.01074 nats. Neither size cleared both complete comparisons. Keep the standard math.
* Changing the MLX CUDA graph limits on a four-core host produced no qualifying speedup. Smaller buffers cost 12.2% more time. Large buffers saved 2.3%. Disabling those graphs saved 3.5%. Each figure is the median of five ratios to default over 64 updates.

## One captured update

The optional [PyTorch path](../../benchmarks/training/rev2_torch_steps.py) records the complete update as a [CUDA graph](https://docs.pytorch.org/docs/2.9/notes/cuda.html#cuda-graphs). It covers gathering the next batch, both network passes, backward, grouped FP32 Muon, AdamW, learning rates and counters. Each 288-position tail runs eagerly. The operator library and training code share the same FP32 master parameters. Initialization came from the original constructor. The Python process training each graph used Torch 2.9.1 with TF32 and reduced-precision BF16 reductions disabled.

The first test compared MLX with the reference graph. Each figure covers all 977 updates on the same 500K BT4-blended positions. The repeat used a new seed, flipped the size order and ran Torch first. Graph capture added 12.45 and 13.91 seconds to the first model of each process and under 0.6 seconds to the second. Small trials can lose much of the advantage to setup.

| Model, seed | MLX seconds | Graph seconds | Update speed | Loss change | Move agreement change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blunder 6397 | 33.92 | 17.07 | 1.987× | +0.00209 | −0.22 pp |
| Blunder 6398 | 22.46 | 16.47 | 1.364× | −0.00903 | +0.93 pp |
| Book 6397 | 32.65 | 22.29 | 1.464× | −0.01390 | +0.79 pp |
| Book 6398 | 23.13 | 21.59 | 1.071× | −0.00367 | +0.50 pp |

Blunder met the 25% speed target twice. Book missed it on the repeat. MLX times varied markedly. The first three policy and value losses agreed within 0.000001 before trajectories separated. The two frameworks make different rounding choices. Treat training as a change in implementation throughout a matched experiment.

## Nine operator combinations

We tried three attention implementations and three ways to compute the learned displacement bias. Each [trial](../../benchmarks/training/rev2_torch_tune.py) timed 64 consecutive updates in five randomized blocks. A candidate had to win at least four blocks with a median time ratio no higher than 0.95. We then trained it and the reference graph to 500K using the same initialization, boards and order within each pair.

The same combination won all four screens. It uses [native BF16 operations](../../benchmarks/models/rev2_torch_fast.py) for normalization, activations and batched matrix products. The [expanded bias](../../benchmarks/models/rev2_torch_relative.py) looks up the 17 shared template columns for the 4,096 square pairs before applying per-head features. This avoids a separate indexed read and backward scatter for every board and head. A custom Triton gather and reduction passed its exact test but ran slower. We did not verify which backend handled the SDPA calls.

| Model, seed | Reference graph seconds | Native + expanded seconds | Update speed | Loss change | Move agreement change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blunder 6401 | 16.64 | 14.83 | 1.122× | +0.00298 | +0.05 pp |
| Blunder 6402 | 17.00 | 15.23 | 1.116× | −0.00061 | +0.09 pp |
| Book 6401 | 21.88 | 19.13 | 1.144× | +0.00193 | +0.04 pp |
| Book 6402 | 22.30 | 19.78 | 1.128× | −0.00247 | +0.09 pp |

These changes cleared the 5% operator threshold twice at both sizes. The speed ratios compare different experiments. Multiplying them would overstate the evidence. Every FP32 graph export in both tables, including the operator controls, gave the same greedy move in MLX and Torch on all 8,192 boards. That checks interoperability for a fixed set of weights. It cannot establish equal strength for two independently trained players.

## Two full 5M students

The [longer check](../../benchmarks/training/rev2_graph_trial.py) used seeds 6351 and 6352 with 80% L1-long targets from the actual Blunder sweep. Each student saw 10 identical 500K shards with matching order hashes, initial weights, optimizer schedules and 9,770 steps. The [captured trainer](../../benchmarks/training/rev2_torch_train.py) kept one set of buffers per fit and copied new data in place at each shard boundary.

| One B200, 10M total visits | Worker time | Boards per second |
| --- | ---: | ---: |
| Shared MLX, two concurrent fits | 460.54 s | 21,714 |
| Native + expanded graph, sequential fits | 430.83 s | 23,211 |

The graph returned both exports 29.71 seconds sooner. **The 6.9% throughput gain missed the 10% follow-up threshold.** Keep shared MLX for this round. Both numbers include staging on the worker and end-of-fit checks. They exclude rental startup, client upload and download. The graph used two CPU cores and only exported the final checkpoint. MLX used four cores, scored intermediate checkpoints and returned both requested snapshots. The graph did additional input conversion and FP32 portability checks. These are timings of two working pipelines. They cannot isolate the effects of an individual kernel.

Graph updates took 152.68 and 152.49 seconds. The worker spent 65.73 seconds preparing inputs, 338.97 seconds inside the two training calls including capture and export, and another 26.14 seconds on process startup and final verification. Capturing the first graph took 10.15 seconds. The second took 0.27. Portable model weights changed zero greedy choices in both FP32 reloads. Loss was lower by 0.00968 and 0.00469 nats than for the MLX pair.

The graph students scored 49.74% against their MLX counterparts on 384 development games (46.69–53.09% over four-ply families). Across the two seeds the change in puzzle solutions was +0.19 pp (−0.29 to +0.66), wins converted +3.32 pp (−1.56 to +8.20) and draws saved zero on the public panels. These exploratory games leave some uncertainty about playing strength.

## What the full GPU experiments cost

The [usage report](../../benchmarks/results/v63-usage.json) counts **$36.20 before credits** against the $40 limit. It includes CPU, memory, egress and unsuccessful attempts. Two project entries totaling $0.05 lacked a corresponding experiment log. They remain in the total. The project had no active jobs when two consecutive reports agreed on all 104 line items.

| Work | Metered USD |
| --- | ---: |
| Pilot and replay | 2.16 |
| Performance experiments | 6.66 |
| Teacher labels | 1.03 |
| Blunder sweep | 9.23 |
| Book development | 6.93 |
| Book confirmation | 10.14 |
| Unmatched project entries | 0.05 |

For planning, use both observed B200 rates for 982,214-parameter Book. All ten models trained on 10M positions each. The first rate counts time within completed fits, including their checkpoint evaluations. The second divides completed visits by the entire time in the GPU reservations. Both exclude client upload and later CPU games.

| Group | Completed visits | Within fits, visits/s | Across reservations, visits/s | 30M at the reservation rate |
| --- | ---: | ---: | ---: | ---: |
| Four controls | 40M | 20,159 | 19,689 | 25.4 min |
| Six confirmation fits | 60M | 13,650 | 12,736 | 39.3 min |

The first confirmation window finished five models. With nine minutes left and the quickest fit over eleven minutes, we stopped the last attempt. The second window checked the five saved receipts and ran only the missing seed and recipe. The jobs, input digests and worker source stayed identical. The 4,710.9 seconds include both windows and count the interrupted run as zero completed visits. The rate inside completed fits also varied across reservations. A single short benchmark would understate the time to budget for the next run.

## Reproduction

Use the [hybrid environment](../training/rev2-hybrid.md#offline-reproduction) and the completed pilot, with `V="$W/v63"`. The GPU image isolates the optional Torch and safetensors packages in a subprocess. The main project stays on MLX. These commands check the configuration offline.

```sh
for trial in first repeat
do
  for kind in share graph tune
  do
    "$P" -B -m benchmarks.training.rev2_cuda_benchmark --work "$W" \
      --pilot "$V/pilot-fp32" --gpu B200 "--$kind" "$trial"
  done
done
"$P" -B -m benchmarks.training.rev2_graph_trial --work "$W"
```

The longer trial requires the earlier graph and operator receipts plus both published Echo models from the [5M sweep](../training/rev2-live.md). Only adding `--execute --out FRESH_DIRECTORY` to an individual trial starts a rental. Trials use one GPU with a 600-second cap. The limit is per invocation.

To verify the results on the SSD, use the completed trials, [development matches](../../benchmarks/evaluation/rev2_league.py) and [public panels](../../benchmarks/evaluation/rev2_dev_checks.py). The graph roster pairs `graph-5m/models/graph-SEED` with `fleet-sweep/models/echo-SEED`. Both seeds play both colors on the screen.

```sh
"$P" -B -m benchmarks.reporting.rev2_cuda --root "$V" \
  --graph graph-b200 --graph graph-b200-repeat \
  --tuned tuned-b200 --tuned tuned-b200-repeat --full graph-5m \
  --out "$V/check/gpu-reproduction.json"
```
