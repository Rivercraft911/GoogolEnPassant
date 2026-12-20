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
