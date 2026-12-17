# Estimating training time

These examples use the completed V5 and V6 runs. [Final results](../results/echo-survival.md#how-the-10m-run-ended)

Run the [read-only progress tool](../../benchmarks/reporting/learning_curve.py) from the repository. It uses the Python standard library. The paths below assume the experiment folders live alongside the repository.

```sh
python -m benchmarks.reporting.learning_curve ../work/v5/runs \
  ../work/v6/runs/compact-reply ../work/v6/runs/echo \
  --pilot ../work/v6/runs/compact-reply-control
```

Add `--json` for machine-readable output. The tool reads configuration, training events and development reports. Each model’s latest logged position count can be ahead of its last saved checkpoint. Only the latter survives an interruption.

### What the numbers mean

Each model gets twenty shards of 500,000 positions. Each shard takes 488 full batches of 1,024 positions and a last batch of 288. That makes 489 updates per shard and 9,780 updates per run.

- After 500,000 positions, 11 warmup updates remain. The next update uses 97.8% of the peak learning rate.
- After 511,264 positions, warmup is complete. Muon uses 0.02 on the transformer matrices and AdamW uses 0.003 on the remaining parameters.
- After 7.5 million positions, linear decay begins. Update 7,336 still uses the peak rate. Update 9,780 uses 1/2,445 of peak. The [schedule](../../src/gep/training/scale_core.py) reaches zero at the next, unused step.

At the first two shared checkpoints, the network matched one of the engine’s highest-rated moves on the following percentages of the same 32,768 development boards. Gains and leads use raw counts before rounding.

| Model | 500k | 1M | Gain in points | Lead over legal Pawn at 1M |
|---|---:|---:|---:|---:|
| Pawn, legal moves | 35.14% | 39.84% | +4.70 | — |
| Pawn, all move pairs | 34.71% | 39.41% | +4.70 | −0.43 |
| Compact | 38.28% | 42.02% | +3.75 | +2.18 |
| Reply | 38.86% | 42.60% | +3.74 | +2.76 |
| Workspace | 39.25% | 42.60% | +3.34 | +2.75 |

The legal Pawn control gained 1,540 matches between checkpoints. Reply gained 1,225, so its lead narrowed by 315. The final ranking remains open. With one training seed and related chess positions, these changes give limited evidence about how reliably an advantage will repeat.

### Estimating wall time

The tool adds changes in logged position counts across workers over the same five to twenty-five minutes of wall time. Include the completed wide pilot for its contribution to past throughput. Its remaining budget is zero. Seven ten-million-position runs require 70 million training examples across models, each seeing the same ten million boards.

The estimate divides remaining examples by each observed aggregate rate. It assumes training continues. Windows overlap and give sensitivity to recent workload. Future evaluation, thermal throttling, sleep or a change in concurrency can add time. Check the timestamp since stale logs can still show a finite estimate.

### Next experiment to separate data volume from optimization

Use two equal disjoint halves A and B of a shuffled one-million-position sample from the [reserve](../datasets/reserve.md). Keep the model, seed, batch size, legal loss and 10M schedule fixed. Create sibling runs from a copied checkpoint with its optimizer state. Use a fresh folder for each branch.

1. Train on A, then compare another shuffled pass over A with a first pass over B. Do the reverse from B. Both paths spend 978 updates. Averaging the two differences helps cancel a lucky or unusually difficult sample.
2. For each path repeat the experiment from the same initialization with a 100-update warmup instead of 500. Change no other setting. This gives an independent comparison of schedule length at each data budget.
3. Compare legal-policy cross-entropy and top-move agreement on the same held-out development boards, together with wall time. A fresh-board advantage at both warmups supports collecting more data. A gain from another pass measures the value of additional optimization on familiar boards.
4. Confirm a promising effect with a new seed before promoting a recipe. Reserve the final held-out boards for the chosen settings.

The standard trainer binds data and optimizer settings to each output folder. A branch runner would need to preserve these identities and verify the forked state. This experiment is a proposal for a separate run.

## Local progress page

Run the following from the checkout. Omit `--watch` for one snapshot. The script reads the logs every 30 seconds. The browser refreshes every 45 seconds. A gap over five minutes hides the estimate until progress resumes.

```sh
python -m benchmarks.reporting.seven ../work/v5/runs ../work/v6/runs ../outputs/Training-v6.html --watch
```

[Back to training](../README.md#training)
