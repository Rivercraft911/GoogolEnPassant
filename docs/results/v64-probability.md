# Why did Book pick the teacher more often?

**Both favored moves gained probability, but L1-long's move gained more.** On 1,663 disagreements, 30M Book gave the teacher's move 28.70% and the blended favorite 19.69% on average. The training target ranks them in the opposite order. Most probability still belongs to other legal moves.

[Method](../training/v64-probability.md) · [Per-group measurements](../../benchmarks/results/v64-probability-30m.json) · [Move quality](v64-quality.md)

## When the two favorites differ

These are mean probabilities on the same 1,663 boards. Each student is the 982,214-weight Book with two traversals, seed 6411 and greedy play. The margin is the probability of the blended favorite minus the probability of L1-long's favorite, in percentage points. The last column counts boards where the blended move ranked first.

| Policy | Blended choice | L1-long choice | All others | Margin | Blended move first |
| --- | ---: | ---: | ---: | ---: | ---: |
| L1-long | 20.69% | 31.80% | 47.51% | −11.11 | 0 |
| 80/20 target | 34.80% | 25.70% | 39.51% | +9.10 | 1,663 |
| Book 2M | 17.96% | 25.53% | 56.51% | −7.58 | 336 |
| Book 4M | 18.68% | 26.66% | 54.66% | −7.98 | 342 |
| Book 8M | 19.19% | 27.75% | 53.05% | −8.56 | 336 |
| Book 10M | 19.26% | 27.92% | 52.83% | −8.66 | 328 |
| Book 30M | 19.69% | 28.70% | 51.61% | −9.01 | 304 |

From 10M to 30M, the blended choice gained 0.44 points [0.18, 0.69] and L1-long's choice gained 0.78 [0.47, 1.10]. The difference between those gains was −0.35 [−0.83, +0.14]. The mean absolute distance from the target margin fell from 20.62 to 20.23 points, a change of −0.40 [−0.86, +0.05]. Neither change in margin was clear at this step.

## How did the overall loss fall?

The reduction in KL to the blend splits into two changes in KL, weighted by the original 80/20 recipe. Each row uses the 10M and 30M models. Values are in nats per board, with positive values denoting improvement. The last row is a subset of the disagreements.

| Boards | Count | Total gain | L1-long part | Archive part | Archive share |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 8,192 | 0.03217 | 0.02494 | 0.00724 | 22.5% |
| Same favorite | 6,529 | 0.02994 | 0.02363 | 0.00631 | 21.1% |
| Different favorites | 1,663 | 0.04093 | 0.03005 | 0.01088 | 26.6% |
| Archive favored by at least 0.10 at 4,096 nodes | 343 | 0.03548 | 0.03320 | 0.00228 | 6.4% |

On those 343 boards, the archive component's interval was −0.0054 to +0.0097 nats. The teacher component's interval was +0.0263 to +0.0404. Book picked the blended move on 79 boards at 10M and 65 at 30M. The archive's top move can differ from the blended favorite. The [move grades](v64-quality.md) count both separately.

The overall error and scores on [fresh opening families](v64-suites.md) improved with more data. We still lack evidence that the student learned to reverse the teacher's preference on these boards. These contributions describe the predictions. Estimating the effect of changing the supervision requires a [matched training trial](../training/v64-focus.md). All intervals here use paired resampling of development boards and omit variation across training seeds.
