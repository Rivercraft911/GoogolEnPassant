# Can the middle layers reason on fewer squares?

The [Hourglass paper](https://arxiv.org/abs/2110.13711) tests learned compression and expansion in hierarchical transformers. The [Funnel Transformer](https://arxiv.org/abs/2006.03236) also reduces sequence length between layers. Neither result establishes an advantage on chess boards. A chess move can depend on the exact square of one distant piece, even when nearby pieces dominate the region.

## Proposed comparison

Compare two [regional networks](../../benchmarks/models/v64_hourglass.py) with the [965,430-parameter 128-channel Book](v64-shapes.md) and the 982,214-parameter reference. Keep two outer traversals, four shared blocks, complete legal move scoring, 64-square sightlines at entry and exit, and one network call. Preserve a separate vector for every square in a residual connection. In each traversal the first and last blocks operate on all squares. Between them, group four neighboring squares into one vector using a learned linear map, apply the two middle blocks to 16 vectors and project each vector back to four distinct square updates. The final projection starts at zero. Internal blocks lack the full board attention bias. Narrow the feed-forward layers to 320 to keep the network under one million parameters. Both transition matrices are in the BF16 blocks optimized with Muon.

| Network | Parameters | Full board blocks | Regional blocks | Total tokens through blocks |
| --- | ---: | ---: | ---: | ---: |
| Standard Book | 982,214 | 8 | 0 | 512 |
| 128 channels | 965,430 | 8 | 0 | 512 |
| One inner traversal | 976,390 | 4 | 4 | 320 |
| Two inner traversals | 976,390 | 4 | 8 | 384 |

The last column omits projections and the move head. Time complete updates on the Mac. Measure four warmup and three rotated rounds of twelve timed updates at batch 512, retaining the original labels, order, seed 6411 and other settings of the [shape screen](v64-shapes.md). Compare ratios within the same round to 128 channels at full resolution. Do not compare short-run losses as chess scores.

**Decision before timing.** A regional model must be at least 10% faster than the full 128-channel control in each round to merit a 2M learning trial. Prefer the two-traversal version if both qualify, to test additional computation at lower cost. Any such trial uses exactly the same four blocks, decay and evaluation as the other shape comparisons. The diagnostic comparison is against 128 channels and standard Book. Look for tactical damage on puzzles and conversion losses in addition to policy loss and games. Use no sealed test data. A speed gain cannot establish strength.

Use the shell setup from the [local timing protocol](v64-speed.md) and run the [complete update comparison](../../benchmarks/training/v64_hourglass.py) with the GPU otherwise free.

```sh
"$W/.venv/bin/python" -Bu -m benchmarks.training.v64_hourglass --work "$W"
```

The aggregate timing file is `work/v64/speed/hourglass.json`. The runner checks each model against the CPU implementation's initial parameters. It discards all timing weights.
