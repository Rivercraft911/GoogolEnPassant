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

## Does the speed survive actual learning?

The [timing screen](../results/v64-shapes.md) selected the 128-channel four-head network with a 384-unit feed-forward layer. Test it as the primary candidate at **2M positions** against the 144-channel six-head reference. Also test two exploratory comparisons if resources permit. The 144-channel three-head shape isolates head count at fixed feed-forward width, and the 192-channel three-head shape is the fastest shallower model. Label these separate from the primary comparison.

Use the four original verified 500K blocks in order. Each model starts from scratch at seed 6411. Keep 512 rows per update with the last 288, the same row order, 3,908 steps, 256 warmup steps, final-quarter decay, 80/20 blend, ordinary value loss, BF16, shape-batched Muon and the same Metal reduction on each fit. Check the initial weights of the reference against the 10M run. Compare full-update time per half million, including the final short batches. Price the exact same teacher labels once per hypothetical standalone run. Keep all models on the same process priority and report remaining variation in observed rates. Do not compare their raw speeds to the ordinary series across different power conditions.

Use greedy play with one forward call and two traversals. Compare paired policy KL on 8,192 V59 boards, match points against the accelerated reference and both fixed rivals from the original 96 development starts, 10,000 public puzzles and 256 won and 256 drawn endings. All are development measures. Include uncertainty by board and opening family, and the independent control and transfer requirements in the [local protocol](v64-local.md). A smaller training time cannot establish a strength gain or parity. No new positions are labeled and no reserved starts are used.

## Reproduce the training comparison

Use the shell setup from the timing section. These commands run the [matched trainer](../../benchmarks/training/v64_geometry.py) sequentially at the same priority. First fit the accelerated reference and primary candidate. The second command adds the two exploratory shapes and the [separately selected regional model](v64-hourglass.md). The default without `--execute` only prints the design.

```sh
caffeinate -i taskpolicy -b nice -n 9 "$W/.venv/bin/python" -Bu -m benchmarks.training.v64_geometry \
    --work "$W" --execute --keys reference 128x4
caffeinate -i taskpolicy -b nice -n 9 "$W/.venv/bin/python" -Bu -m benchmarks.training.v64_geometry \
    --work "$W" --execute --keys 144x3 192x3 inner2
```

Creating `work/v64/geometry/6411/STOP` interrupts this study. Repeating the command verifies each saved full-block cursor, including both optimizers. No model overwrites a main-series file. Training weights include the architecture record beside the tensors. Load them with `v64_geometry.load` for evaluation.

## Reproduce the evaluation

Run the [CPU evaluation](../../benchmarks/reporting/v64_geometry.py) after the first pair finishes. Append `--all` once all five models are trained. The second run verifies and reuses the first pair's games and panel cases. The two reports are `primary.json` and `all.json` under the same study directory on the SSD. The full comparison includes 2,880 games with repeated openings. Each player faces L1-long and Pawn, and every alternative faces the accelerated reference. The regional model also faces 128 channels at full resolution. Use opening-family uncertainty when comparing their scores.

```sh
taskpolicy -b nice -n 15 "$W/.venv/bin/python" -Bu -m benchmarks.reporting.v64_geometry --work "$W"
```

## Check the accelerated recipes against ordinary Book

We can reuse the fully decayed [2M diagnostic fit](v64-forks.md) to check the entire change from the original trainer. This is an extra comparison specified before grading the 2M and architecture fits. It leaves the primary contrast against the accelerated reference unchanged. Check the exact order, initialization of the reference, targets, warmup, decay, row count and update count. The accelerated and ordinary references differ in optimizer batching, bias gradient implementation and possible GPU variation. The ordinary fit used a different power setting. Use the matched timing experiments for comparable rates.

After the five-model report and early games, play each of the five models against the ordinary fit. Reuse and recheck the 2M games against both fixed rivals, including the original 2M games from the early forecasts. Report paired changes relative to ordinary Book for all move and game panels. The extra matches add 960 unique games. Count previously reported games only once. This one-seed development comparison cannot establish noninferiority.

```sh
taskpolicy -b nice -n 15 "$W/.venv/bin/python" -Bu -m benchmarks.reporting.v64_geometry \
    --work "$W" --ordinary
```
