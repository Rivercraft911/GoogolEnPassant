# Which skip connections does Blunder use?

**The trained players depend on the intermediate states.** Removing paths from those states changed 32.12% of greedy moves. Removing only the links from the raw board embedding changed 3.42%. Both edits kept the normal residual connections in every block.

[Players and measurements](../../benchmarks/results/v63-depth.json) · [Depth mixing](../../benchmarks/models/rev2_sprint.py) · [Diagnostic](../../benchmarks/reporting/rev2_depth.py) · [Trial order](../training/rev2-live.md#checking-the-leading-design)

## Evidence from two seeds

The network applies four shared blocks twice in one call. Before each block it can add earlier states using a different learned scalar for each path. The ordinary residual stream always carries the previous output. Eight block applications allow 28 additional connections, bringing the Blunder total from 469,142 to 469,170 weights.

After 5M positions at seeds 6351 and 6352, all 28 coefficients agreed in sign. The correlation between the two vectors was 0.989. The seven paths from the initial embedding accounted for 74% and 69% of the sums of absolute coefficients. Activations have different scales, so coefficient size alone can give a misleading impression of each path's importance.

| Edit to fitted weights | Mean archive loss ↓ | Greedy moves changed | Archive agreement |
| --- | ---: | ---: | ---: |
| Unchanged | 1.63558 | 0% | 50.69% |
| Remove direct links from the embedding | 1.63647 | 3.42% | 50.74% |
| Keep only links from the embedding | 1.84903 | 32.12% | 44.89% |
| Remove all extra links | 1.85381 | 32.64% | 44.95% |
| Exchange the 28 weights between seeds | 1.65518 | 10.94% | 50.00% |

Each row uses the same two checkpoints and 8,192 familiar development positions on CPU. Loss is cross-entropy in nats against the archive policy. Agreement counts any move tied for the best recorded score. These edits test sensitivity after training. They cannot tell us which paths a newly trained model needs, or how many moves ahead a player can reason. The controlled match against a newly trained ordinary Echo measures the architecture's benefit.

## Reproduction

Run from the checkout after completing the [5M sweep](../training/rev2-live.md). The roster points to the ordinary Echo and depth-mixing models in seed order. The diagnostic changes weights in memory and leaves every checkpoint untouched.

```sh
"$P" -B -m benchmarks.reporting.rev2_depth --work "$W" \
  --arms "$V/plans/sweep-arms.json" --out "$V/check/depth-replay.json"
```
