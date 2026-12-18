# Learning curves and cost

These [descriptive checks](rev2.md#learning-curves-and-cost) use CPU inference and the 128 V61 development openings. Each game comparison swaps colors and preserves capped games as bounds. Reuse the same SSD output directory to resume.

## Completed confirmation pairs

From the checkout, set `F` to the [freeze directory](rev2-confirmation.md) and `PIN` to the original printed contract digest. Add `--seed 6211` for a single completed Blunder pair. Omit the seed to pool all three pairs at a size.

```sh
export PYTHONPATH="$PWD/src:$PWD" TMPDIR="$PWD/../work/tmp"
W=../work
P="$W/.venv/bin/python"
OUT="$W/v63/cost-checks"
for size in blunder book
do
  for stage in cost curves latency
  do
    "$P" -B -m benchmarks.reporting.rev2_cost_checks --work "$W" --out "$OUT" \
      --contract "$F/contract.json" --contract-sha256 "$PIN" --size "$size" --stage "$stage"
  done
done
```

* **Cost** reports cumulative optimizer seconds and ordinary cross-entropy at each probe. It interpolates at the last common time, with zero, full or one-sixth teacher cost charged up front. A null result means no measured overlap. `teacher_s` is the full shared cache charge per single-student scenario. `used_shards_s` counts only positive teacher shares. L1-long records inference time. BT4 records label generation including file I/O and validation.
* **Curves** compares the 1M and 5M snapshots from the 10M schedule against their matched archive snapshots. Use `--marks 1 5 10` to include the final fits on these same starts.
* **Latency** measures one complete legal decision per CPU call. After 32 warmup positions, each pair sees three seeded permutations of 384 boards with alternating first player. The groups are development openings, pairdev roots with more than 12 pieces and roots with up to 12. Use a quiet machine and a fresh output directory for a new measurement. Raw timings are in nanoseconds and summaries in milliseconds.

## Independent 5M leaders

Set `ARMS` to the JSON roster used by `rev2_league`. Choose names present in that roster. The example compares Echo and the pure-teacher student to the same V27 Blunder trained on 10M boards with seed 2701. This comparison changes both budget and data order.

```sh
"$P" -B -m benchmarks.reporting.rev2_cost_checks --work "$W" --out "$OUT" \
  --arms "$ARMS" --control echo --leaders echo pure --stage v27
"$P" -B -m benchmarks.reporting.rev2_cost_checks --work "$W" --out "$OUT" \
  --arms "$ARMS" --control echo --leaders pure --stage latency
```
