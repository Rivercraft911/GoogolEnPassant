# Fewer square vectors in the middle layers

A Book variant with **976,390 parameters** ran 60% faster per training update than the accelerated 982,214-parameter Book in a short M4 Pro timing comparison. It retains all 64 squares in the outer layers, including a full residual connection. Between these layers the model works with 16 regions, each containing a two-by-two group of squares. Repeating the regional updates kept the network fast even at twelve total block calls.

[Hypothesis and selection criterion](../training/v64-hourglass.md) · [All timings](../../benchmarks/results/v64-hourglass.json)

| Network | Full / regional block calls | Positions per second | Relative to Book | Relative to 128 channels |
| --- | ---: | ---: | ---: | ---: |
| Book | 8 / 0 | 3,002 | 1.000× | 0.835× |
| 128 channels | 8 / 0 | 3,595 | 1.198× | 1.000× |
| One inner traversal | 4 / 4 | 5,581 | 1.857× | 1.552× |
| Two inner traversals | 4 / 8 | 4,805 | 1.601× | 1.337× |

Each entry is the median of three rounds. Each round measures 12 complete BF16 updates on the same 6,144 positions per model after four initial warmups. Round speeds are compared to the control in that round. The models all use the [same accelerated optimizer and bias gradient](v64-speed.md). The results reproduce the [earlier 128-channel gain](v64-shapes.md) to within a tenth of a percentage point.

Both regional variants cleared the 10% threshold against 128 channels in every round. As planned, the deeper one advances to a 2M learning comparison. Its additional block calls cost about 16% more training time than the shorter regional network. The measured rate excludes labeling, evaluation, loading, and checkpointing. These timings alone cannot establish playing strength.
