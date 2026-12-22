# Training guide

[Project guide](../README.md) · [Results](../results/README.md) · [Code and commands](../../benchmarks/README.md)

## Book at 180M

Book saw 180 million positions once each. Its [training record](v65.md) explains how it reused 60M labels and the first 45M training visits. The [final study](../results/v65.md) compares two finished schedules with the same architecture.

These protocols document the original runs. Commands using `$W` assume an external directory of positions, model weights and verification records. The [selection](../datasets/rev2-supply.md#selection-for-a-180m-run) and [checkpoint audit](../results/v64-ready.md) describe those inputs. A fresh checkout can [check the published results](../../README.md#check-the-results) without them.

| Step | Procedure | Implementation |
| --- | --- | --- |
| Extend the labels | [Selection and checks](v65.md#local-preparation) | [Input verifier](../../benchmarks/data/v65_inputs.py) |
| Restore and train | [Training and recovery](v65.md#training-and-recovery) | [Book runner](../../benchmarks/training/v65_book.py) · [Optimizer state](../../benchmarks/training/rev2_prefix.py) |
| Compare finished players | [Local scoring](v65.md#local-scoring) | [Games](../../benchmarks/reporting/v65_games.py) · [Puzzles, endings and forecasts](../../benchmarks/reporting/v65_panels.py) |

Each position enters training once on this schedule. A reasoning pass is a trip through the shared blocks inside one move prediction. The two passes use the same trained weights.

## Reproduce a study

| Topic | Methods | Results |
| --- | --- | --- |
| Independent training comparison | [Decision rules](rev2.md#what-qualifies) · [Frozen protocol](rev2-confirmation.md) | [Blunder and Book](../results/rev2-confirmation.md) |
| Development games | [Greedy play](rev2-play.md) · [Opening suites](v64-openings.md) | [Opening groups](../results/v64-suites.md) |
| Scaling | [Earlier proposal](rev2-scaling.md) · [Local schedules](v64-local.md) · [Early checkpoints](v64-forks.md) | [Scaling study](../results/v64.md) |
| Compute | [Local timing](v64-speed.md) · [GPU cost checks](rev2-cost-checks.md) · [Budget assumptions](rev2-budget.md) | [Mac](../results/v64-speed.md) · [GPU](../results/rev2-cuda.md) |
| Self-play | [Game outcomes](echo3.md) · [Sampling](rev2-selfplay.md) · [Local test](v64-rl.md) | [Game decisions](../results/rev2-selfplay.md) · [Local results](../results/v64-rl.md) |

The [matched Blunder study](v64-size.md) stopped after the 10M fit.
Longer fits, the [inference timing comparison](v64-inference.md) and
the [cross-model error analysis](v64-errors.md) remain separate plans.

## Earlier training methods

[Policy and value losses](training.md) · [Release selection](model-family.md) · [Learning curves](learning-curve.md) · [Research notes](study.md) · [First peer experiments](training.md#earlier-tests-of-peer-learning-and-self-play)

Historical plans preserve the thresholds, costs and data available at the time. Read the corresponding results before reusing a proposed configuration.
