# Results by question

[Project guide](../README.md) · [Latest study](v65.md) · [Experiment log](../models/versions.md) · [Aggregate scores](../../benchmarks/results/)

## How strong is Book?

Each row is a finished schedule for **Book**, with 982,214 parameters and one training seed.
The scores below use both colors from the same 320 development opening
families. A draw earns half a point. Each opponent comparison covers 640 games.

| Positions | vs Pawn | vs L1-long | Puzzles / 10,000 | Wins converted / 256 |
| ---: | ---: | ---: | ---: | ---: |
| 10M | 47.27% | 30.86% | 7,297 | 200 |
| 30M | 53.91% | 36.80% | 7,523 | 230 |
| 60M | 58.13% | 38.98% | 7,627 | 233 |
| [180M](v65.md) | 61.02% | 40.47% | 7,769 | 240 |

[Book 180M scored 56.17% against 60M](v65.md#direct-play) on those openings.
The paired changes against Pawn and L1-long both have intervals that include zero.
[180M records](../../benchmarks/results/v65.json) · [Teacher misses](v65.md#puzzles-and-teacher-errors) · [Stockfish 19](v65.md#stockfish-19)

[Summary through 60M](v64-update.md) · [Head-to-head with V1 for all three sizes](v64-releases.md) · [Opening breakdowns and intervals](v64-suites.md) · [Aggregate match scores](../../benchmarks/results/v64-extra-60m.json) · [Puzzle and ending records](../../benchmarks/results/v64-recovery.json)

The [scaling forecasts](v64-refit.md) use the original 96 starts. For example,
the 180M score against Pawn there was [60.94%](v65.md#forecast-check). Keeping those starts separate
lets us check the forecasts against the data they were built on.

## What changed with more training?

| Question | Evidence |
| --- | --- |
| Did extra data help in direct play? | [180M vs 60M](v65.md#direct-play) · [10M, 30M and 60M games](v64-suites.md#the-final-doubling) · [Later moves](v64-switch.md) · [Repeat visits](v64-replay.md) |
| Which mistakes remain? | [Puzzles L1-long misses](v64-recovery.md) · [Engine judgments](v64-quality.md) · [Move probabilities](v64-probability.md) |
| How big is the gap to L1-long? | [Training and model differences](v64-gap.md) · [Stockfish at two search budgets](v64-stockfish.md) |
| How much might scaling help? | [Earlier predictions](v64-laws.md) · [Forecasts through 60M](v64-refit.md#forecasts-through-60m) · [Time and data](v64-ready.md) |

## Which experiments changed the recipe?

- **Training targets.** [Three-seed confirmation](rev2-confirmation.md) tested the 80/20 blend against archive training. The [5M screen](rev2-sweep.md), [10M development comparison](rev2-replication.md) and [larger teacher test](rev2-transfer.md) used other runs.
- **Architecture.** [Model sizes](rev2-size.md), [extra passes at play time](rev2-passes.md), [training at depth](v64-depth.md), [a late third pass](v64-late.md) and [attention heads](v64-heads.md) test different ways to use compute.
- **Consequences.** [Regret targets](rev2-regret.md), [reply forecasts](rev2-forecast.md), [game outcomes](rev2-returns.md), [exact endings](rev2-consequences.md) and [self-play](v64-rl.md) look beyond the teacher’s preferred move.
- **Throughput.** [Local measurements](v64-speed.md) cover labels, training and inference. [GPU experiments](rev2-cuda.md) record measured performance and charges.

The [local study](v64.md) and [Rev 2 tables](rev2-table.md) cover other trials, including ideas we set aside. The [independent 10M matches](rev2-strength.md) and the [development comparisons above](v64-suites.md) use different test sets.

## Earlier models

[Release 1.0.0](v27-scale.md) · [Sub-million baselines](sub-million.md) · [Centered Echo 2](echo2.md) · [Echo 2 speed tests](echo2-speed.md) · [Echo 3 whole games](echo3.md) · [First policy experiments](rev2-development.md)

Check whether an older report used a locally trained Pawn or the released weights. A full puzzle solution requires every solver move.
