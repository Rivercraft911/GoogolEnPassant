# Googol En Passant documentation

Start with the [first release results](results/v27-scale.md), [how Echo picks a move](models/echo.md) and [the comparison with other small players](results/sub-million.md).

## Models

- [Blunder, Book and Holy Hell](training/model-family.md) and the five small-player trials
- [Model versions, experiment numbers and loading a checkpoint](models/versions.md)
- [How the original player reads the board](models/architecture.md) and [how CompactReply reuses four blocks](models/half-review.md)
- [Echo](models/echo.md) and [the cost of sharing board summaries across moves](models/shared-read.md)
- [Eight blank slots for reasoning](models/deliberate.md), [EchoWorkspace](models/echo-workspace.md) and [EchoRecall](models/echo-recall.md)

## Training

- [Who teaches the player?](training/training.md) and [how it could teach itself](training/study.md)
- [Training on ten million boards](training/scaling.md) and [tracking progress](training/learning-curve.md)
- [Testing move choices on a Mac](training/fast-experiments.md) and [speeding up board training](training/backbone-speed.md)
- [A proposed test of predicting a peer’s reply](training/peer-future.md)

## Datasets

- [The 200M audit, new puzzle lines and endgames over one or six turns](datasets/quality.md)

- [Prepare a small dataset](datasets/data.md) and [check how positions are selected](datasets/next-data.md)
- [Keep a second set of ten million boards separate](datasets/reserve.md)

## Results

- [Faster teacher labels and training schedules for Echo 2](results/echo2-speed.md)

- [Echo 2 and the first tests of comparing every legal move](results/echo2.md)

- [Blunder, Book and Holy Hell at release](results/v27-scale.md) and [the verified aggregate](../benchmarks/results/v27-scale.json)

- [Blunder at 61M, the gap to Pawn and how often the right move ranked second](results/blunder-61m.md)

- [Where Blunder gained 415 puzzles between 5M and 10M positions](results/blunder-10m.md)

- [Voting across seeds and ranking moves with missing scores](results/teachers.md)

- [The two 1M finalists, L1-long distillation and a 14-layer Echo](results/hybrid.md)

- [Testing close moves, extra passes and self-play credit](results/refinements.md)

[How much depth does Echo need?](results/scale-screen.md) compares 23 short training runs from 469K to 9.92M parameters, then checks when a second pass helps and what one self-play update changed.

[Do board changes and opponent replies improve Echo?](results/move-edits.md) compares 13 training variants across three orders.

Each experiment records what we knew at that point. The early comparisons use our own Pawn trained on the same boards. The [sub-million comparison](results/sub-million.md) includes the released models.

- [Training on positions with one saving move](results/echo-survival.md) and [where Echo loses hard puzzles](results/echo-misses.md)
- [Learning from two competing moves](results/echo-consequences.md), [scaling to 102,400 positions](results/echo-distillation.md) and [comparing eight candidates](results/echo-eight.md)
- [EchoWorkspace on hard puzzles](results/hard-puzzles.md) and [choosing between its top two moves](results/duel.md)
- [Learning from self-play outcomes](results/outcome-pilot.md)
- [The half-size challenge](results/half.md) at [2M](results/at-2m.md), [3M](results/at-3m.md) and [5M](results/at-5m.md) training positions

[Project home](../README.md) · [Benchmark records](../benchmarks/README.md)
