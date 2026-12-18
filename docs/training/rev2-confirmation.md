# Confirming one Rev 2 recipe

Use the [existing qualification criteria](rev2.md#what-qualifies) after selecting a single development nominee. Blunder uses seeds 6211–6213 and Book uses 6221–6223. Each seed compares a fresh nominee with archive Echo on the same 20 shards, 10M positions, 19,540 updates and common initialization. Keep both intermediate checkpoints at 1M and 5M. Only the 10M models qualify.

The [frozen decision](../../benchmarks/results/v63-confirmation-contract.json) uses ordinary Echo with the 80/20 policy blend at both sizes. Verify SHA-256 `ec88ba26eb894701025d8aa4d6448090e5b17e7a2c92e27305ea8be60d422ec8` against the independent copy here before using the working manifest. See the [10M comparison](../results/rev2-replication.md) for the selection evidence.

## Preview the decision

From the checkout, set `PLAN` to the development job matrix, `NAME` to the exact job key, `REPORT` to the selection evidence and `WHY` to the reason for choosing it. A job key selects the architecture, teacher, blend, schedule and optional regret objective. The new runs replace the development seed, size, checkpoints and length.

```sh
export PYTHONPATH="$PWD/src:$PWD"
export TMPDIR="$PWD/../work/tmp"
W=../work
P="$W/.venv/bin/python"
F="$W/v63/confirmation"
"$P" -B -m benchmarks.training.rev2_freeze --work "$W" --out "$F" \
  --jobs "$PLAN" --nominee "$NAME" --selection "$REPORT" --decision "$WHY" \
  --label-manifest "$LABELS" --pilot "$PILOT" --blunder-gpu B200 --book-gpu B200
```

BT4 requires a verified 20-shard label manifest. A 5M cache is insufficient. Omit `--label-manifest` for L1-long or archive targets. Omit the GPU option for any size assigned to the Mac. Omit `--pilot` when both sizes use the Mac. Each size keeps one backend, batching mode and development file across all six fits. The compact CUDA file must match all five original arrays byte for byte.

The preview reads opening counts and hashes from the manifest. It leaves the books closed. When the decision is final, add `--write` once. This creates a new directory with `contract.json` and one job matrix per GPU size. Record the printed SHA-256 as `PIN` with the selection evidence. Keep that original value for every subsequent command.

## Train and verify

For a Mac size, use `--stage fit --sizes blunder` or `--stage fit --sizes book` with the confirmation command below. For a GPU size, give its `jobs-SIZE.json` to [rev2_fleet](../../benchmarks/training/rev2_fleet.py) with the same GPU, pilot and BT4 manifest, if applicable. Inspect its offline estimate before any paid operation. The freeze command cannot rent compute.

On the SSD, link each published GPU model directory `FLEET/models/NAME` to `work/v61/runs/confirm/NAME` using an absolute symlink target. Here `NAME` is the new job key, for example `blunder-candidate-6211`. Keep the fleet requests, receipts, costs and results in place.

```sh
"$P" -B -m benchmarks.training.rev2_confirm --work "$W" \
  --contract "$F/contract.json" --contract-sha256 "$PIN" --stage verify
```

Verification checks both models, the training order, input identity, snapshots and any fleet receipts without reading the books. Run `--stage matches` and `--stage panels` separately after the decision is locked. For these three stages, `--ready` processes published pairs in any seed order and skips incomplete pairs. Use `--wait` to follow fits in schedule order.

## Grade both sizes

The final grade requires every assigned fleet to have published its complete result, all three matched pairs per size and the original match and guardrail checks. Keep the two reports separate.

```sh
for size in blunder book
do
  "$P" -B -m benchmarks.reporting.rev2_gate --work "$W" --size "$size" \
    --contract "$F/contract.json" --contract-sha256 "$PIN" --out "$F/report-$size"
done
```
