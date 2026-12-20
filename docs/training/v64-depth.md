# Does Book need to learn the third pass from the start?

[Adding a pass at inference](../results/rev2-passes.md) reduced the match score of 10M Book to 44.64% against the same weights at two passes. Training a separate three-pass player from scratch at 1M gave 52.73% against a two-pass control. That one-seed result fell short of the 55% goal. The 10M trajectory lets us test the difference between training at greater depth and switching late for much less cost.

## Locked comparison

Use the [local 10M Book](v64-local.md), seed 6411, and the same 20 verified blocks in the same order. All players have 982,214 parameters and make one forward call, without search, at every turn. One pass applies all four shared blocks. Keep the original Metal kernels, BF16, 512-board batches with the last 288, 19,540 updates, 256 warmup steps, final-quarter decay, both optimizers and 80/20 policy fixed. Do not reuse any weights from the accelerated shape trials.

| Run | First 7.5M | Last 2.5M | Passes during play | New training visits |
| --- | ---: | ---: | ---: | ---: |
| Completed control | 2 | 2 | 2 | 0 |
| Full | 3 | 3 | 3 | 10M |
| Late | 2 | 3 | 3 | 2.5M |

The full run starts with the same initial weights as the control. Late takes the control's saved pre-decay state, including master weights, both optimizers and random stream. Its first extra pass occurs at step 14,656. Check the full training history, order and hashes against the source, including at a restart. No new teacher labels are needed.

## Readout

The primary measurement is full versus control. Late versus control is secondary. Both use the [same development procedure](v64-evaluation.md) as the main 10M run, with 96 opening histories from 50 families, both colors, greedy moves, 320-ply cap and draws worth half. Check gains in same-opponent games against L1-long and Pawn. Compare policy error on V59, complete public puzzle lines and won and drawn endings. Give paired intervals by family for games and by case for the other comparisons. Count the common control once.

Keep the [promotion rules](v64-local.md#decision). All fits share a seed. This measures matched data. The full model uses 50% more block applications in training, the late model 12.5% more. Both spend 50% more block applications per decision. Measure actual update time separately, allowing for power differences. A late loss would test the cost of switching depth at decay, without settling the question for full training.

The main 60M trajectory and the five 2M architecture comparisons have priority. Run locally with the other optional schedules when time and power permit. If power limits the comparison to late, mark the primary result as pending.

## Reproduce

Use the [local shell setup](v64-local.md#local-reproduction) and the completed 10M fit. The [trainer](../../benchmarks/training/v64_depth.py) validates the source and stores separate states in `work/v64/depth/6411`. The [comparison](../../benchmarks/reporting/v64_depth.py) reuses the verified 10M control games and panels. On the original M4 Pro the two- and three-pass initial parameters had identical digests on Metal. CPU initialization differed from Metal. The restored state at step 14,655 matched on both devices.

```sh
caffeinate -i nice -n 9 "$P" -Bu -m benchmarks.training.v64_depth --work "$W" --arms full late --execute
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_depth --work "$W"
```

To run the smaller diagnostic alone, select `--arms late` for training and `--late-only` for evaluation. A `STOP` file in `work/v64/depth/6411` interrupts this comparison. Resume by repeating the original commands after removing the stop request. A restart uses the last complete block.
