# Matched update speed below one million weights

**Book ran 19.8% faster at the same depth** with 128 channels, four attention heads and a 384-wide feed-forward layer. That is about 16.5% less time per training position. Its three speed ratios were 1.201×, 1.198× and 1.196× on the M4 Pro. The [full 2M runs](v64-geometry.md) confirmed the throughput gain and found a loss of tactical accuracy.

[Timing plan](../training/v64-shapes.md) · [All rounds](../../benchmarks/results/v64-shapes.json)

Each trial used a fresh model on the same real inputs at the beginning of the 10M learning rate schedule. The table gives median throughput and paired ratios across three rounds of 12 complete BF16 updates at 512 positions, after four warmup updates. All versions used the same Metal gradient and batched Muon, including the reference. The main scaling run uses standard math. These speedups cannot be directly applied to that run.

| Width | Heads | Feed-forward | Block calls | Weights | Positions/s | Paired speed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 144 | 6 | 304 | 8 | 982,214 | 3,007 | 1.000× |
| 128 | 4 | 384 | 8 | 965,430 | 3,604 | 1.198× |
| 128 | 8 | 384 | 8 | 975,862 | 2,942 | 0.979× |
| 128 | 4 | 400 | 8 | 990,006 | 3,465 | 1.153× |
| 144 | 3 | 304 | 8 | 974,486 | 3,543 | 1.180× |
| 160 | 5 | 384 | 6 | 977,146 | 3,709 | 1.235× |
| 192 | 6 | 240 | 6 | 988,886 | 3,652 | 1.215× |
| 192 | 3 | 512 | 4 | 999,966 | 4,623 | 1.538× |
| 128 | 4 | 192 | 12 | 971,622 | 3,141 | 1.046× |

At 128 channels and 384 feed-forward units, the four-head version processed 22.5% more positions per second than the eight-head version. It computes half as many 64 × 64 attention maps. The head width and other tensors also change. The 144-channel version with three heads has nearly the same throughput as the fastest eight-call model. The [attention comparison](../training/v64-heads.md) holds width fixed.

The fastest version overall called its two shared blocks twice. That halves the number of block calls. It is a separate exploratory test of the trade between speed and depth.
