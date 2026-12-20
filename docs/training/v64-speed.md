# Local throughput measurements

Measure label generation and student operations separately. They share the same GPU lock with the main experiment. All timing copies use the first verified V64 block, ordinary FP32 L1-long, and the 982,214-weight two-pass Book. Never save these warmup or timing weights as training checkpoints. The default model and production paths remain unchanged.

```sh
export PYTHONPATH="$PWD/src:$PWD"
W="$PWD/../work"
export TMPDIR="$W/tmp" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for job in labels updates
do
  "$W/.venv/bin/python" -Bu -m benchmarks.training.v64_speed "$job" --work "$W" \
      --batches 16 --repeats 3 --out "$W/v64/speed/$job.json"
done
```

Each round uses the same inputs across all methods. Rotate and reverse method order. Compare throughput on each round to its own baseline and report median ratios. Include readback and synchronizations in the timing. Exclude one warmup per method, loading weights and data from disk, and correctness comparisons. Peak memory includes resident arrays from other methods. Shared CPU and power limits can move the clock rate, so repeat promising results separately.

* Labels use disjoint sets of 8,192 archive positions per round and compare every move probability to the verified stored labels. Vary the baseline batch of 64, try MLX scaled dot product attention, and fuse the teacher's query-key scores, spatial bias, softmax and weighted output in a Metal kernel. Record peak absolute difference, mean total variation, number of changed first choices and exact agreement. Any change for this series requires a separate full-block, byte-exact confirmation and an accurate cache receipt. An approximate optimization needs its own quality test and data series.
* Updates use BF16, 16 batches of 512 positions per round, identical permutations, master parameters, optimizer settings and full 10M schedules. Compare repeat noise, shape-batched Muon, a Metal reduction of the relative bias gradient, the combination and less frequent readback. Include both passes, gradients, optimizer state updates, loss checks and final synchronization. Measure relative weight differences against a second ordinary run. The timed runs cover early warmup only. Preserve the main training recipe across checkpoints.

A reported throughput increase applies only to the measured part. For the full study combine measured time for 60M fresh labels, 70M student visits and the extra time spent on validation, loading and evaluation. The three schedules independently would require 100M student visits. Shared copies save 30% of those visits, even when the label cache is already available.

## CPU games

```sh
"$W/.venv/bin/python" -Bu -m benchmarks.selfplay.v64_speed --work "$W" \
    --out "$W/v64/speed/games.json"
```

The faster player builds inputs directly from bitboards, iterates legal moves once and retains the original tie-breaking order. The optional referee skips a threefold claim check only if no pair of positions with the same occupancy and side to move has appeared since the last pawn move or capture. This is necessary even for a draw claimed in anticipation of the next move. At 99 half-moves or after a repeated pair, the normal claim rules apply. Python-chess still checks all automatic game endings.

Use the 10M Book at seed 6221 and original L1-long, greedy single calls on CPU. Replay the existing development lines first. Regenerate all 192 games twice in six alternating blocks of 16 starts. Require both paths to reproduce every recorded move, seat, terminal cause and result. Report generation time including the referee and copying full histories, excluding independent verification. The `policy_s` field includes input encoding and move selection. These are timing copies of V63 games and never additional strength evidence.

## Full-block agreement and report

After the timing trials, generate the alternative labels in memory and compare every entry to the original first block. Only the measurements persist. These commands use the shell variables above.

```sh
"$W/.venv/bin/python" -Bu -m benchmarks.training.v64_label_check --work "$W" \
    --out "$W/v64/speed/block.json"
"$W/.venv/bin/python" -B -m benchmarks.reporting.v64_speed --work "$W" \
    --out "$W/v64/speed/results.json"
```

The [first report](../results/v64-speed.md) records both chosen moves and floating-point differences.

## Try exact alternatives

The [second kernel probe](../../benchmarks/training/v64_tile.py) leaves each of the three matrix products in MLX or implements it with matching eight-wide SIMD matrix instructions. The test compares the rounding of the two scaled additions and the four-element softmax chunks. First run all layout and numerical tests on an idle Metal device. The screen rejects any changed probability byte, including the final partial batch. A candidate must then beat the control by at least 5% in all three paired rounds to justify a separate full-block test. This is a screening rule. The main cache still requires implementation provenance, a full audit and exact agreement on a complete block before a switch.

```sh
V64_TILE_METAL=1 "$W/.venv/bin/python" -Bu -m unittest -f tests.training.test_v64_tile
"$W/.venv/bin/python" -Bu -m benchmarks.training.v64_tile --work "$W" \
    --out "$W/v64/speed/tile.json"
```

## Smaller teacher batches

Larger batches lost throughput in the first screen. Compare 16, 24, 32 and 48 to the reference at 64, retaining the original FP32 code and the same disjoint input draws as in the first screen. Include short final batches. Use full power for this short timing screen. Advance only a variant winning by at least 5% in all three rounds with byte-identical probabilities. Before considering any change, check a complete 500,000-position block against the original probabilities. Keep the current training series unchanged.

```sh
"$W/.venv/bin/python" -Bu -m benchmarks.training.v64_speed small --work "$W" \
    --batches 16 --repeats 3 --out "$W/v64/speed/small.json"
```

Check the [only qualifying batch](../results/v64-speed.md#smaller-batches-kept-every-probability) against the full original block. This reruns the original teacher without changing the cache.

```sh
"$W/.venv/bin/python" -Bu -m benchmarks.training.v64_label_check --original32 \
    --work "$W" --out "$W/v64/speed/block32.json"
```

## CPU priority under concurrent training

A short probe on the plugged-in laptop suggested that starting CPU evaluation in the macOS background class is much slower than simply using a positive nice value. Check the effect with the same workloads before using it to plan the remaining CPU evaluations. Keep the GPU worker at background priority for these measurements. Do not change system settings or other applications.

Use the V63 10M Book at seed 6221 and its fixed L1-long rival. Sample three disjoint groups of 256 positions per player from their previous 192 development games. Each player only sees boards on which it moved. Use the original CPU decision function and batches of 32. Warm up with 32 other boards per player. Run each paired trial in fresh processes with `nice -n 13`, alternating which starts first. Start one of each pair with `taskpolicy -b`. Exclude loading and warmup time. Include input encoding, CPU inference and legal move choice. Compare every decision between modes and with the recorded moves. This measures the effect of the scheduling class on these two processes under concurrent load. It is distinct from a kernel speedup or a matched power comparison.

Use the lighter nice-only restriction for CPU scoring if it runs faster in all six comparisons and the choices match exactly between classes. Otherwise keep the current scheduling policy. Keep the number of scoring processes fixed and monitor the battery separately.

Run the [comparison](../../benchmarks/selfplay/v64_qos.py) from a normal foreground shell under the same environment as the other CPU tests. The parent starts paired processes sequentially with each priority.

```sh
"$W/.venv/bin/python" -Bu -m benchmarks.selfplay.v64_qos --work "$W"
```

The [result](../results/v64-speed.md#cpu-process-priority) supports launching new scoring processes with `nice -n 13` alone. The initial loss run launched under the previous setting. GPU priority is a separate power decision.

## Reuse of deterministic CPU decisions

The [audit of historical games](../results/v64-speed.md#how-often-do-development-games-repeat-a-decision) suggests a limited opportunity for repeated fixed rivals. Time the same 192 Book 6221 vs L1-long games as the CPU speed comparison. Use the faster CPU input builder and draw checks in both arms. Populate a separate L1-long lookup from the other 18 V63 student matchups against L1-long, excluding all 6221 games. Time the construction separately and count all moves loaded. Begin the candidate's own lookup empty. Add both players' new decisions as the games proceed. The full referee and history remain intact.

Alternate order across six groups of 16 opening pairs. Measure end-to-end games on a single CPU process. Require all recorded moves, opening identities, colors and outcomes to match for both arms. Report median paired speed ratio, total time including lookup preparation and the number of similar matchups needed to recover that preparation cost at the observed mean saving. Treat a median gain below 5% or fewer than five faster groups as insufficient. Use no stochastic decisions, training data or sealed starts. The original development-grade protocol remains unchanged.

```sh
nice -n 13 "$W/.venv/bin/python" -Bu -m benchmarks.selfplay.v64_memo --work "$W"
```
