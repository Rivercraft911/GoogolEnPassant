# Matching the geometry of Book to the GPU

Book processes a board twice. At the current size, each attention head has 24 channels and the hidden layers have 144 and 304 channels. Different matrix sizes may make better use of the GPU. Speed also depends on the number of heads and blocks. This experiment measures complete updates with similar parameter counts. No single architectural cause can be assigned from such comparisons.

[Timing code](../../benchmarks/training/v64_shapes.py) · [Original speed results](../results/v64-speed.md)

Use the first verified half-million rows of the local scaling series. Apply the same Metal relative-bias gradient and shape-batched Muon to all shapes, including the reference. Keep two passes, legal move scoring, the 80/20 targets, BF16 and 512 boards per step fixed. Before timing, verify the reference has the same initial parameters as the ordinary 982,214-weight Book at seed 6411. Each shape starts at the beginning of a 10M schedule. Discard all timing weights. There is no evaluation on hidden positions.

| Width | Heads | Feed-forward | Shared blocks | Parameters |
| ---: | ---: | ---: | ---: | ---: |
| 144 | 6 | 304 | 4 | 982,214 |
| 128 | 4 | 384 | 4 | 965,430 |
| 128 | 8 | 384 | 4 | 975,862 |
| 128 | 4 | 400 | 4 | 990,006 |
| 144 | 3 | 304 | 4 | 974,486 |
| 160 | 5 | 384 | 3 | 977,146 |
| 192 | 6 | 240 | 3 | 988,886 |
| 192 | 3 | 512 | 2 | 999,966 |
| 128 | 4 | 192 | 6 | 971,622 |

Time three rounds of 12 updates after four warmup updates. Rotate order across rounds, including a reversal. Report the ratio to the reference within each round. If a shape with four shared blocks is at least 10% faster in **every** round, prioritize the highest median ratio for a learning comparison. Rank by throughput alone at this stage. The different-depth shapes are exploratory. No rate measurement establishes playing strength. Compare to other GPU timings only after accounting for which optimizer and bias code each uses.

```sh
export PYTHONPATH="$PWD/src:$PWD"
W="$PWD/../work"
export TMPDIR="$W/tmp" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
caffeinate -i nice -n 9 "$W/.venv/bin/python" -Bu -m benchmarks.training.v64_shapes \
    --work "$W" --out "$W/v64/speed/shapes.json"
```
