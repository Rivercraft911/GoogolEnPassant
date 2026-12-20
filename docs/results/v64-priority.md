# Which boards benefited most from more training?

**Progress in other seeds predicted where the next improvement would occur.** Half the boards accounted for 73.6% of the subsequent decrease in Book's archive loss and 70.9% of Blunder's. Within each comparison, the selected boards accounted for 80.2% and 87.3% of their respective increases in choosing an archive-best move.

[Prespecified comparison](../training/v64-priority.md) · [All measurements](../../benchmarks/results/v64-priority.json) · [Original size study](rev2-size.md)

Each model had three training seeds. For each seed we ranked the same 8,192 development boards by the average decrease in archive cross-entropy from 1M to 5M visits in the **other two** seeds. We checked whether this predicted the seed's improvement from 5M to 10M. Every rule selected half of each material group, with ties split evenly. All six players completed full training. Book had 982,214 parameters and Blunder 469,142. Both used the same 80% L1-long policy blend, two passes and greedy move selection.

| Half chosen by | Book share of loss decrease | Blunder share | Extra Book hit gain | Extra Blunder hit gain |
| --- | ---: | ---: | ---: | ---: |
| Early progress in peers | 73.6% | 70.9% | +1.32 pp | +1.81 pp |
| Remaining peer error | 65.3% | 68.0% | +0.09 pp | −0.32 pp |
| Legal move count | 53.4% | 54.8% | −0.07 pp | −0.15 pp |
| Archive score count | 47.2% | 47.6% | −0.06 pp | −0.02 pp |
| Uniform | 50.0% | 50.0% | 0.00 pp | 0.00 pp |

Extra hit gain is the additional percentage-point improvement per selected board compared with a random half. Book gained 3.51 points in the progress group and 2.19 overall. Blunder gained 4.24 points in that group and 2.43 overall. The resampled 95% intervals on the excess gains were +0.87 to +1.77 points and +1.37 to +2.26 points. All six individual seed differences were positive.

On the same comparison the additional loss decrease was 0.0375 nats per selected board for Book (95% interval 0.0324 to 0.0425) and 0.0337 for Blunder (0.0284 to 0.0388). Intervals use paired resampling of the development boards. The three rankings for each size share information. Treat the results as descriptive evidence conditional on these checkpoints.

## What it would cost

The strongest rule needs four evaluations of each board. That cost could exceed the savings from dropping half the updates. The cheaper count rules failed the screen. A practical alternative needs a low-cost predictor or a way to reuse the rankings across many fits.

These are evaluation positions. We cannot infer which **training** positions produced the gains, how much the other half contributed to learning or how well selective training would play. The next comparison should rank fresh training data with a cheaper approximation and include data selection in the timing. Retain a uniform stream to protect rare positions and grade ordinary games, tactics and endgames independently.

## Can cheap summaries replace the four evaluations?

**Neither approximation cleared the 65% screen on both sizes.** Retain uniform training. The forecast using existing labels did identify positions where players became more likely to pick a top archive move. That is a weaker finding than evidence for pruning.

We fitted two ridge regressions to Blunder's early progress on 16,384 fresh training positions. The positions were absent from the original 10M set under four orientations. The same 8,192 development boards served only for evaluation. As above, each ranking selected half of every material group.

| Features | Parameters | Book share of loss decrease | Blunder share | Extra Book hit gain | Extra Blunder hit gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archive only | 55 | 53.4% | 54.8% | −0.06 pp | −0.10 pp |
| Archive plus cached L1-long | 210 | 60.4% | 61.2% | +1.57 pp | +2.10 pp |

Excluding the seed used to produce the training targets left Blunder at 56.7% and 65.9% respectively. No Book seeds produced ranking targets. The original screen uses all three seeds of both sizes. Both regressions and all measurements reproduced exactly on a second run.

On one background CPU process the two Blunder passes used to make training targets took 251 seconds combined. With inputs in memory, fitting took 0.16 and 0.84 seconds. Ranking the development boards took 0.040 and 0.128 seconds. These single timings exclude I/O. The second rule needs teacher labels in advance. It could only reduce downstream student work if effective in training. It would not save the cost of teacher inference.

[Ranking protocol](../training/v64-priority.md#cheaper-ranking-before-any-training-pilot) · [Ranker costs and results](../../benchmarks/results/v64-rank.json)

## Does progress in Blunder transfer to Book?

A [single Blunder seed](../../benchmarks/results/v64-transfer.json) at 1M and 5M identified half the boards that accounted for **67.4%** of the subsequent loss decrease in another Blunder and **59.5%** in Book. Averaged across all nine Blunder to Book pairings, the selected half improved by 0.0151 nats more than a random half (95% interval 0.0115 to 0.0186). The three separate source seeds gave Book shares of 59.7%, 58.8% and 59.9%. All three missed the required 65%.

At the [original Mac speeds](v64-speed.md), both small-model calls together would need to rank about 3,447 boards per second to break even if half the labeling and half the training could be dropped without losing strength. Under the [predeclared rule](../training/v64-priority.md#transfer-a-single-blunder-trajectory) we stopped this filter before GPU timing. The stronger four-call rule remains an opportunity for reuse across experiments. This evidence favors continuing to use the complete set while testing less expensive ways to train each board.
