# Measured local speedups

With the original architectures on the M4 Pro, a fused kernel gave **1.55× the labeling throughput** and the fastest student update gave **1.10× the training throughput**. The [10M, 30M and 60M control series](../training/v64-local.md) keeps the original training implementation and cache contract. We used the faster [CPU scheduling policy](#cpu-process-priority) for scoring. The [different architectures](v64-hourglass.md) have a separate baseline.

[Timing protocol](../training/v64-speed.md) · [Measured rates, error and paired ratios](../../benchmarks/results/v64-speed.json)

## Generating labels

All variants read the same three disjoint groups of 8,192 positions on MLX 0.32.5. The throughput and paired speed ratios are medians. The count of changed choices is relative to the stored reference at batch 64. A double check on every board in the source block follows below.

| FP32 method | Batch | Positions/s | Relative speed | Exact probabilities | Changed choices |
| --- | ---: | ---: | ---: | --- | ---: |
| Original | 64 | 5,097 | 1.00× | Yes | 0 |
| Original | 128 | 4,516 | 0.89× | Yes | 0 |
| Original | 256 | 4,362 | 0.86× | Yes | 0 |
| Original | 512 | 4,094 | 0.81× | Yes | 0 |
| MLX scaled attention | 128 | 4,590 | 0.90× | No | 0 |
| Fused Metal | 64 | 7,909 | 1.55× | No | 0 |
| Fused Metal | 128 | 7,082 | 1.39× | No | 0 |

On all 500,000 boards, the [fused kernel](../../benchmarks/models/v64_teacher.py) generated probabilities in 60.65 seconds. The existing receipt recorded 95.22 seconds for the original implementation on that block. These two full-block measurements were taken at different times. They include the last partial batch. They exclude loading and compression.

The top move matched on **500,000 of 500,000**. Mean total variation was 4.33 × 10⁻⁷ and the largest absolute probability difference was 3.99 × 10⁻⁶. The probability bytes differed on 499,480 boards. The kernel changes the floating-point reduction order. Reserve it for a separate cache and quality test. These 500,000 include the 24,576 timed cases.

## Training Book

The 982,214-weight student used 512 boards per update. Each variant saw the same 4 warmup and 48 timed updates. A timing round covers 16 updates. The last column compares final master weights to the reference in relative Euclidean norm. Even a fresh execution of the same code and seed produced different tensors.

| Method | Positions/s | Relative speed | Faster rounds | Weight difference |
| --- | ---: | ---: | ---: | ---: |
| Original | 2,604 | 1.00× | 0/3 | 0 |
| Original repeated | 2,607 | 1.00× | 1/3 | 0.543% |
| Batch Muon by matrix shape | 2,634 | 1.01× | 3/3 | 0.542% |
| Metal relative bias gradient | 2,758 | 1.06× | 3/3 | 0.548% |
| Both | 2,881 | 1.10× | 3/3 | 0.542% |
| Read back every 32 updates | 2,604 | 1.00× | 2/3 | 0.542% |

At these short-run rates, 60M fresh labels and 70M training visits would take 10.74 hours of GPU work. Using both faster implementations projects 8.86 hours, a saving of 1.88 hours or 17.5%. That estimate omits I/O, audit, evaluation, power limits and changes in sustained performance. Neither the estimate nor the early parameter differences establish equivalent playing strength. Using a shared pre-decay checkpoint already avoids another 30M visits compared with three separate fits. At the original rate that saves about 3.2 hours.

## Playing games on CPU

The new input builder and draw check reproduced all **15,348 moves** after the opening in **192** prior games. The 10M Book at seed 6221 and L1-long each used one forward pass per decision. The faster code took 48.73 seconds against 50.62 seconds across all games. The median paired speed ratio was 1.048× across six blocks, with five faster blocks. The range of 0.85× to 1.29× warrants caution about the overall speedup.

Work outside policy calls ran 2.02× as fast, but accounted for only 3.39 seconds of the original total. Most of the time went to the network and its inputs. Further referee optimization has little room to help overall throughput.

## Can the frozen cache use a faster implementation?

The first [exactness probe](../training/v64-speed.md#try-exact-alternatives) screened 20 Metal implementations using five ways to group the matrix products and four ways to round the scaled additions. All passed the numerical GPU tests against the FP32 reference. On the same 256 shuffled rows and 32 final rows of the first training block, all 20 preserved the top move and **none** reproduced every probability byte. Every version had the same maximum difference of 1.55 × 10⁻⁶ and mean total variation of 4.11 × 10⁻⁷. No version advanced to paired speed trials or the full block. These 288 examples include a short final batch and come from the same source as the earlier test.

[All exactness checks](../../benchmarks/results/v64-tile.json)

## Smaller batches kept every probability

Using the **original teacher at batch 32** increased median paired throughput by 7.25% and preserved the bytes of all probabilities across the full 500,000-board block. It was the only batch to exceed the [5% threshold](../training/v64-speed.md#smaller-teacher-batches) in every round. The paired comparisons on 24,576 positions used subsets of the same block.

| Batch | Median positions/s | Median paired speed | Smallest paired gain | Same bytes in all three rounds |
| ---: | ---: | ---: | ---: | --- |
| 64 | 5,853 | 1.000× | 0% | Yes |
| 16 | 5,865 | 1.001× | −0.6% | Yes |
| 24 | 6,178 | 1.056× | 4.6% | Yes |
| 32 | 6,283 | 1.073× | 6.4% | Yes |
| 48 | 6,163 | 1.053× | 4.3% | Yes |

Generation for all 500,000 boards took 79.38 seconds with the smaller batch. The stored original time of 95.22 seconds came from another session. The paired speed ratio is more reliable. It implies about 6.8% less labeling time at these rates. For the current series the cache contract specifies 64, so the 32-board setting is a candidate for the next cache version. On a different GPU or software version repeat the [accuracy and speed checks](../../benchmarks/results/v64-small.json).

## How often do development games repeat a decision?

Across the [7,296 previous development games](../../benchmarks/results/v63-endpoint-games.json), 73,898 of 573,795 decisions after the opening had appeared before for the same weights. **Every repeat used the same move.** The [audit](../../benchmarks/reporting/v64_reuse.py) checked the stored game receipts. It grouped standard positions by piece types, colors, turn, castling rights and legal en passant square, excluding clocks and move history. The referee still needs both to handle draws.

| Player | Decisions | Repeats | Share |
| --- | ---: | ---: | ---: |
| L1-long | 141,950 | 26,918 | 19.0% |
| Pawn | 145,593 | 28,553 | 19.6% |
| 19 student checkpoints | 286,252 | 18,427 | 6.4% |
| All | 573,795 | 73,898 | 12.9% |

The [12.9%](../../benchmarks/results/v64-reuse.json) is a count of avoidable decisions if every result is retained. It excludes lookup costs and says nothing about the speed of smaller inference batches. A cache could help repeated fixed-rival evaluations. It would need a timing test and exact game replay to check for batch effects. Leave the current scoring code unchanged. Never reuse sampled moves across training games.

Reproduce with `"$W/.venv/bin/python" -Bu -m benchmarks.reporting.v64_reuse --work "$W"` using the [local setup](../training/v64-speed.md).

## CPU process priority

The background setting used for simultaneous CPU tests caused a substantial slowdown. At the same positive nice value of 13, launching a fresh scoring process without the macOS background scheduling class gave the following rates.

| Player | Background decisions/s | Nice only, decisions/s | Paired speed ratio |
| --- | ---: | ---: | ---: |
| 10M Book, seed 6221 | 46.7 | 645.2 | 13.66× |
| L1-long | 37.1 | 451.1 | 12.11× |

The [paired comparison](../../benchmarks/results/v64-qos.json) measured three rounds of 256 positions per player in 32-board CPU batches while the GPU was labeling new data at background priority. Every selection agreed across modes and with all 1,536 recorded moves. Median ratios are taken within rounds. The timings include input preparation and legal move choice. They exclude process startup, model loading, chess adjudication and game logging. Other experiments shared the laptop.

Use `nice -n 13` alone for subsequent CPU scoring. Each call still uses the original model and inputs. This recovers throughput lost to a process setting and will vary with machine load. Do not multiply it into GPU or model speed estimates. It says nothing about relative energy use.

### Replaying a familiar opponent

The [follow-up](../training/v64-speed.md#reuse-of-deterministic-cpu-decisions) used L1-long's moves from 18 historical matchups to test a lookup on a separate 192-game match with Book 6221. All **15,348 decisions** in that match reproduced exactly. The lookup reused 2,047 L1-long and 170 Book decisions. Book started with no saved decisions. Both players could reuse their own new choices on later visits to the same position.

The [six paired trials](../../benchmarks/results/v64-memo.json) all favored reuse, with a median speed ratio of **1.166×**. Total play fell from 30.87 seconds to 26.32 seconds. Loading 134,260 decisions covering 109,389 distinct positions added 2.00 seconds. The first comparison therefore took 28.32 seconds including setup, saving 8.2%. The [benchmark](../../benchmarks/selfplay/v64_memo.py) ran on a single CPU process under the lighter priority restriction with the same referee and input optimizations in both arms. Do not compare absolute rates across separate sessions.

These openings recur across models. Fresh opening suites may repeat fewer positions and future checkpoints may diverge. Use this result for repeated development play only. Keep fresh evaluation and stochastic self-play separate.

## Power and student throughput during the 30M fit

On the 45W adapter, we launched the 30M Book process with `taskpolicy -b nice -n 9` and removed the background setting with `taskpolicy -B` during the data audit. Throughput stayed below that of the earlier 10M run. At update 43,965 we checked the saved 22.5M prefix against the rotating optimizer state, then started a fresh process with `nice -n 9`. The saved state hash began with `fdf2b2447787e5cf`. The loader verified the full state. Both processes used the original 982,214-parameter two-pass Book and batch 512.

| Training window | Complete 500K blocks | Optimizer seconds | Positions/s |
| --- | ---: | ---: | ---: |
| 20.5M–22.5M | 4 | 1,116.02 | 1,792 |
| 22.5M–24.5M | 4 | 711.91 | 2,809 |

The observed **1.57×** rate difference would save about 25 minutes over the last 7.5M positions. To reproduce the timing calculation, sum `train_s` in entries 41–44 and 45–48 of the zero-indexed 30M model curve. Divide two million by each sum. Exclude checkpoint I/O, diagnostics and restart time. The change coincided with the start of learning-rate decay. This sequential observation cannot isolate a causal effect or be combined with the separate optimizer benchmark.

The Mac's system load averaged 40.8W over 778 seconds before the restart and 59.6W over 573 seconds of steady training after it. These samples come from differences in the accumulated power and sample counters. They cover parts of the training windows and include the rest of the laptop. With the same power supply, the slower process gained battery charge and the faster one consumed it. Use the normal launch for short runs or adequate external power. Check battery trends when choosing a sustained rate.

## Preparing the 60M positions

The 120 half-million blocks on the external drive contain 1,780,941,412 legal move entries. Their compressed files total 11.27 GB. The first 20 and 60 block records match the complete 10M and 30M manifests. These positions are shared across training budgets.

| Distinct rows added | Teacher seconds | Preparation seconds including teacher | Stored GB |
| --- | ---: | ---: | ---: |
| First 10M | 1,877.46 | 1,968.72 | 1.89 |
| Next 20M | 3,848.74 | 4,553.93 | 3.77 |
| Final 30M | 5,471.54 | 6,387.66 | 5.62 |
| All 60M | 11,197.74 | 12,910.30 | 11.27 |

The original FP32 teacher at batch 64 averaged 5,358 positions/s. Including preparation brings the rate to 4,647 positions/s, about 3 hours 35 minutes for the full cache. Sum the `seconds`, `preparation_s`, `bytes` and `legal` fields from each distinct entry of `manifest120.json` once. These are measurements of successful preparation within blocks. They exclude time between jobs, restarts, the later source audit, student fitting and play.

After the last block, we launched a normal-priority scheduling class with nice value 9. The [source audit](../../benchmarks/data/rev2_cache.py) checked all 60M rows against the source and teacher masks and regenerated 256 teacher distributions per block. All 30,720 sampled distributions matched exactly. The interval from the manifest to the verified receipt was 409.5 seconds, including the relaunch. That is 3.41 seconds per block compared with 16.06 during the earlier 30M audit. Processor scheduling and other workloads differed between runs.

The 60M [training request](../training/v64-local.md) binds the manifest beginning `48174fdc8b88b4f3`, verification beginning `ad813997cfcbbd1b` and the 30M model record beginning `ccb82c0d1fbe67d8`. Training resumes at 22.5M from the earlier pre-decay state, after 43,965 updates.

## Charging while training Book

We launched the 60M fit at normal priority with nice value 9. The 60 W adapter supplied about 57.7 W. At the saved 45M boundary we lowered the running trainer’s priority with `taskpolicy -b -p` and its process ID. At 48M we restored normal priority with `taskpolicy -B -p` on the same process. The training process kept its weights, random stream and optimizer state throughout. The 45M pre-decay checkpoint verified at update 87,930.

| Priority | Training window | Optimizer seconds | Positions/s | Power sample | System load | Net into battery |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Normal | 42.5M–45M | 897.36 | 2,786 | 1,768 s | 61.2 W | −3.49 W |
| Background | 45.5M–48M | 1,373.51 | 1,820 | 1,674 s | 42.9 W | +14.72 W |
| Normal again | 48.5M–51M | 896.90 | 2,787 | 1,542 s | 60.4 W | −2.74 W |

Each speed uses five complete blocks. We omitted the first block after each switch. The power windows span longer periods around those measurements. They include the rest of the Mac, evaluations and checkpoint writes. We used differences in the system load and signed battery energy counters divided by the number of samples. The background window added about 6.85 Wh while training continued.

With those loads, a long run could spend roughly 16–19% of elapsed time at lower priority and hold charge. Divide the magnitude of the normal drain by the sum of that drain and the background charging rate. Weighting the two update rates by time gives about 2,600–2,635 positions/s, roughly 5–7% below uninterrupted normal training. This estimate assumes unchanged power demand and excludes transitions and I/O. Measure again when the charger, processor load or model changes. The earlier 30M run started in the background and did not recover full speed until a relaunch.
