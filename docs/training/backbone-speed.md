# Faster board training on Apple silicon

EchoWorkspace has 470,494 parameters. Four shared transformer blocks run twice for each board. Two experiments address the cost of those eight block calls.

## Keep both passes

The [split projection experiment](../../benchmarks/training/split_qkv.py) changes how each attention block separates queries, keys and values. MLX can join three gradients with a single concatenation. The original indexing generated three gather operations and three scatter sums per call in the inspected CPU graph. Parameters, attention masks, optimizer, learning rate and board order stay the same.

Use a fresh SSD directory. The following command runs the first 500,000 training boards of a 10M schedule for both players. Both save standard weights and a full optimizer checkpoint. The split player has its own name in the manifest. The existing trainer defaults are unchanged.

```sh
python -m benchmarks.training.split_qkv --data "$DATA" --out "$SSD_RUN/split-test" \
  --through-shard 1 --arms echo-workspace echo-workspace-split
```

Use the original architecture name to load a split player's exported weights for play. Echo and CompactReply also support the split path. Only EchoWorkspace has GPU training timings here.

The [Metal benchmark](../../benchmarks/training/metal_backbone.py) adds three changes to that split. It reads the two move endpoints together and combines the board key and content projections. It batches the 24 Muon matrices by shape while keeping each matrix's own normalization. It also computes the gradient of the board bias with a custom Metal kernel. Each of 225 relative displacements gets a separate sum over its square pairs in float32. This avoids competing scatter updates. Use Muon for this experimental player.

```sh
python -m benchmarks.training.metal_backbone --data "$DATA" --out "$SSD_RUN/metal-test" \
  --through-shard 1 --arms echo-workspace echo-workspace-metal
```

| Full training path | First run, boards/s | Repeat, boards/s | Gain in repeat |
| --- | ---: | ---: | ---: |
| Original | 869 | 872 | Baseline |
| Split only | 963 | 1,001 | +14.7% |
| Split, move readout and grouped Muon | 978 | No repeat | N/A |
| Combined with Metal bias gradient | 1,018 | 1,034 | +18.5% |

Both timing runs used the same 2M seed 701 checkpoint and optimizer on an M4 Pro using MLX 0.32.5. We replayed a training prefix solely for timing. The clock covered gathering 1,024 boards per update, forward and backward passes, Muon and AdamW, loss readback and device synchronization. Each path had two untimed warmup steps. The first screen used four paired blocks of six steps. The repeat tried all six orders of the remaining three paths with six steps per block. Other training processes shared the GPU. The Metal path beat its paired baseline in all ten blocks. A gain of 18.5% in throughput corresponds to about 16% less update time at fixed board count. Compilation, I/O and evaluation are additional costs.

At fixed weights, legal policy logits and losses matched on 128 boards in fp32 and bf16. In the repeat, relative bf16 gradient differences were 0.64% for Metal and 0.66% for a second original pass. After 38 updates the full-precision weights differed by 0.52% in relative L2 norm. These implementations change floating-point reduction order. Separate tiny runs verified pause, resume and strict loading of weights and optimizer states in the stock trainer.

For a separate quality check, both versions trained on the next 16,384 boards after the same 2M checkpoint. The original player loaded both final states at step 1,972. The table uses the regular fp32 evaluation path.

| Continuation | Ordinary hits / 32,768 | Policy cross-entropy | Lines / 10,000 | 1600+ / 3,778 |
| --- | ---: | ---: | ---: | ---: |
| Standard | 14,499 | 1.87512 | 4,840 | 875 |
| Metal | 14,498 | 1.87523 | 4,827 | 872 |

The paired difference in ordinary agreement was -0.003 percentage points. Puzzle differences were -13 overall and -3 on harder lines. The paired standard error for the overall puzzle gap was 4.6 lines, conditional on these two checkpoints. The drop warrants replication across seeds and repeat runs of the reference implementation. It cannot establish equal long-run playing strength. Repeat the comparison over longer prefixes and paired games before changing the default. [Timing and quality results](../../benchmarks/results/v16-backbone.json)

## Change the training schedule

The [depth benchmark](../../benchmarks/training/depth_warmup.py) tests one pass for the first 64 updates and two for the next 32. Both branches start from identical seed 701 parameters and train on the same 98,304 positions. Each branch reloads its exact master weights, momentum, AdamW buffers and step counters at the transition so MLX traces the new computation. Evaluation uses both passes.

```sh
python -m benchmarks.training.depth_warmup --data "$DATA" --puzzles "$PUZZLES" \
  --out "$SSD_RUN/depth-701" --seed 701 --switch 64 --steps 96
```

| Schedule | Boards | Ordinary hits / 32,768 | Policy cross-entropy | Public lines / 10,000 | 1600+ / 3,778 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 96 full updates | 98,304 | 10,026 | 2.4605 | 2,157 | 326 |
| 64 short + 32 full | 98,304 | 9,757 | 2.4992 | 2,155 | 307 |
| 64 short + 56 full | 122,880 | 10,470 | 2.4045 | 2,193 | 330 |

One pass reached 1,341 boards/s compared with 757 for two. Peak memory for the whole benchmark process during the early phase was 3,001 versus 4,096 MiB. After the switch, speeds were 778 and 775 boards/s. We excluded the first eight updates of each phase from warm rates. The baseline's first block took 44.6 seconds with cold startup. Weighting the measured warm rates by phase length gives 129 versus 91 seconds of training for the 96 updates, or 1.42× projected throughput. This excludes loading, checkpoint transfer and evaluation.

The faster schedule lost 0.82 percentage points of ordinary move agreement at equal board count. The total puzzle difference was two lines, with a paired standard error of 25. The 19-line hard deficit had a standard error of 11.8. Timing and ordinary move quality both matter.

The last row is a separate extension. It used 24 more full updates on the next 24,576 boards. Those updates took 28.4 seconds, inside the estimated savings of 37.9 seconds. GPU load changed between runs. The comparison uses 25% more data and an estimated time budget. These are early warmup results for a single seed. Repeat with other seeds and a fixed elapsed-time budget before relying on the shortcut. No experimental player replaced a live run.

[Benchmark results](../../benchmarks/results/v16-backbone.json)

[Back to training](../README.md#training)
