# Googol En Passant · Research guide

[Latest study](results/v65.md) · [Results by question](results/README.md) · [Training guide](training/README.md) · [Experiment log](models/versions.md) · [Source guide](../src/gep/README.md)

Start with [one move through Echo](models/echo.md) for a tour of the network. To see what changed during training, compare the [four finished Books](results/README.md#how-strong-is-book) or browse the [individual studies](models/versions.md#experiment-index).

The research question is whether a player with fewer than a million parameters can reach grandmaster strength in a single forward pass. We test against [Pawn and L1-long](results/sub-million.md) and several fixed budgets of Stockfish search. Only the opponents configured to search look ahead through a game tree.

## Book at 180 million positions

[Book at 180M](results/v65.md) scored 56.17% against the finished 60M player.
The 95% interval was 53.75–58.59% on the 320 primary opening families.
The two 982,214-parameter models shared their [first 45M visits](training/v65.md#what-the-mac-completed).
The larger budget added 142 full puzzle solutions, including a net 37 on L1-long’s misses.

## Measured results

| Study | What we learned | Scope |
| --- | --- | --- |
| [180M Book](results/v65.md) | 61.02% vs Pawn, 40.47% vs L1-long and 7,769 puzzles solved | One seed, 640 development games per opponent |
| [60M Book](results/v64-suites.md#the-final-doubling) | 58.13% vs Pawn, 38.98% vs L1-long and 52.97% vs 30M Book | One seed, 640 development games per opponent |
| [10M training comparison](results/rev2-confirmation.md) | Blunder scored 59.90% and Book 61.20% against their archive-only controls | Three new seeds per size, 1,536 games each |
| [Original players](results/v27-scale.md) | Blunder, Book and Holy Hell use the original Echo architecture | Release 1.0.0, different data budgets |

Scores give half a point for a draw. The [opening suites](results/v64-suites.md)
test different kinds of positions. Compare models on the same starts.
[Stockfish results](results/v65.md#stockfish-19) depend on its search budget.
We have no human Elo estimate from these games.

## Models

- [Blunder, Book and Holy Hell](models/echo.md) have about 469K, 982K and 9.9M weights. The [size study](results/rev2-size.md) matches training budgets.
- [Rev 2](results/rev2-checkpoint.md) keeps Echo and trains its policy on 80% L1-long probabilities and 20% archive probabilities. The archive supplies the value target.
- [Echo 2](results/echo2.md) compares legal moves with their rivals. [Echo 3](results/echo3.md) learns from whole games. Both are experiments.
- Earlier architectures include [Reply](models/architecture.md), [CompactReply](models/half-review.md), [Workspace](models/deliberate.md), [EchoWorkspace](models/echo-workspace.md), [EchoRecall](models/echo-recall.md) and [Shared Read](models/shared-read.md).

## Results

Use the [results guide](results/README.md) for the latest games, puzzle lines, endgames, scaling forecasts and earlier trials. The [experiment log](models/versions.md) lists each study in order. The [score files](../benchmarks/results/) contain aggregate measurements.

## Training

Start with [how training works](training/training.md), then choose a [protocol](training/README.md). The [benchmark guide](../benchmarks/README.md) maps the protocols to the code. The [published score files](../benchmarks/results/) can be checked with Python alone. Repeating the original fits requires data and checkpoints stored separately.

## Datasets

| Task | Reference |
| --- | --- |
| Prepare positions | [Encoding and preparation](datasets/data.md) · [Archive coverage](datasets/rev2-supply.md) |
| Check the current selection | [180M data audit](results/v64-ready.md) · [Opening exclusions](datasets/rev2-scale-openings.md) |
| Keep tests separate | [Development openings](datasets/opening-suites.md) · [Reserved tests](datasets/v64-holdout.md) |
| Interpret earlier results | [Older pools](datasets/reserve.md) · [Overlap and evaluation quality](datasets/quality.md) · [Other data sources](datasets/next-data.md) |

The older 200M pool includes the 180M pool. A stricter placement check found 211 older blind positions in Blunder’s training pool. Use a fresh holdout for Blunder.
