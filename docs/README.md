# Where the project stands

**Current through V59 · 17 December 2026** · [Experiment log](models/versions.md) · [Scores](../benchmarks/results/) · [Source guide](../src/gep/README.md)

We want a search-free player with at most 471,028 weights that beats [released Pawn](results/sub-million.md) in games and full puzzle lines. The longer-term question is whether a sub-million model can reach grandmaster strength. We have no rating yet.

## Models

- **Released** · [Blunder, Book and Holy Hell](results/v27-scale.md) use [Echo](models/echo.md). V27 chose the design. Blunder is our small reference, Book leads our three on puzzles, and Holy Hell only trained on 1M boards.
- **Experimental** · [Centered Echo 2](results/echo2.md) adds 256 weights to compare moves with their rivals. [Model code](../benchmarks/models/echo2.py) · [Training code](../benchmarks/training/echo2.py)
- **Earlier ideas** · [Reply](models/architecture.md), [CompactReply](models/half-review.md), [Workspace](models/deliberate.md), [EchoWorkspace](models/echo-workspace.md), [EchoRecall](models/echo-recall.md) and [Shared Read](models/shared-read.md).

## Results

[V59](results/echo2-speed.md#v59-does-replay-help-at-one-million-positions) compared **two schedules for the same 469,398-weight Echo 2**. Across three matched seeds, early single passes plus replay cut fit time from 241 to 227 seconds. Move loss rose from 1.7810 to 1.7933. Replay won 94 games, drew 170 and lost 120. We kept full depth and skipped the four-hour run.

**Open question** · Does centered Echo 2 beat original Echo at 1M? [V54](results/echo2.md#v54-does-it-work-on-three-new-seeds) favored it at 65,536 boards. A fair next test would keep full depth, teacher labels, board order and seeds matched.

Earlier reports use a locally trained Pawn unless they specify released Pawn. A top-move match on an ordinary board differs from solving every move in a puzzle. Public puzzles have informed earlier experiments.

## Training

[How training works](training/training.md) · [Release selection](training/model-family.md) · [Self-play](results/outcome-pilot.md) · [Teachers](results/teachers.md) · [Run benchmarks](../benchmarks/README.md)

[Training curves](training/learning-curve.md) · [Peer-learning exercises](training/study.md) · [Proposed reply prediction](training/peer-future.md) · [Data sources](datasets/next-data.md)

## Datasets

[Prepare boards](datasets/data.md) · [Verified pools](datasets/reserve.md) · [Overlap, puzzles and endgames](datasets/quality.md)

The 200M pool includes the 180M pool. The V44 audit found 211 older blind positions in Blunder’s training pool under stricter placement matching. Use a fresh holdout for Blunder. Training counts belong to individual runs. Git contains the code, summaries and aggregate scores. The SSD holds the raw data, checkpoints, run logs and offline report. From the checkout, see `../work/v59/`, `../releases/v1.0.0/` and `../outputs/Googol-En-Passant.html`.
