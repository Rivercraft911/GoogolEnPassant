# Where the project stands

**[Project update](results/v64-update.md) · 21 December 2026 UTC** · [V64 local study](results/v64.md) · [Pretraining decision](results/rev2-checkpoint.md) · [Experiment log](models/versions.md) · [Scores](../benchmarks/results/) · [Source guide](../src/gep/README.md)

The moonshot is grandmaster strength or better with fewer than a million parameters and no search. We aim to beat [released Pawn](results/sub-million.md) at half size and surpass L1-long by a clear margin in games and full puzzle lines. The [current ratings](results/rev2-strength.md) apply only to the engine matches.

The first [learning curves](results/rev2-laws.md) compare 19 finished fits on a common set of boards and 7,296 games. The [local scale experiment](training/v64-local.md) measures the 10M, 30M and 60M Book schedules with shared early training. Three [shorter schedules](training/v64-forks.md) test whether early measurements predict later strength. A separate [speed study](results/v64-speed.md) checks the costs of labeling, training and playing games.

On the [320 additional openings](results/v64-suites.md#the-final-doubling), 60M Book scored 52.97% against 30M, 58.13% against Pawn and 38.98% against L1-long. The [continuation games](results/v64-switch.md#30m-to-60m) show better play after move 30. [Puzzle gains](results/v64-recovery.md) concentrate on lines L1-long already solves. The [forecasts](results/v64-refit.md) stop at 60M measured positions, with 180M left as an extrapolation. A [matched Blunder comparison](training/v64-size.md) uses the same data to check whether the advantage of a larger model grows.

## Models

- **Released** · [Blunder, Book and Holy Hell](results/v27-scale.md) use [Echo](models/echo.md). V27 chose the design. Blunder is our small reference, Book leads our three on puzzles, and Holy Hell only trained on 1M boards.
- **Experimental** · [Echo 3](results/echo3.md) carries move information across two board passes. It learns from game outcomes, including decisions in the endgame. [Trial design](training/echo3.md)
- **Experimental** · [Centered Echo 2](results/echo2.md) adds 256 weights to compare moves with their rivals. [Model code](../benchmarks/models/echo2.py) · [Training code](../benchmarks/training/echo2.py)
- **Earlier ideas** · [Reply](models/architecture.md), [CompactReply](models/half-review.md), [Workspace](models/deliberate.md), [EchoWorkspace](models/echo-workspace.md), [EchoRecall](models/echo-recall.md) and [Shared Read](models/shared-read.md).

## Results

In [independent matches](results/rev2-confirmation.md), Blunder scored **59.90%** and Book **61.20%** against matched archive training over 1,536 games each. Every fit used the same 10M positions. The new move targets improved complete puzzles by 6.69 and 8.21 percentage points and conversion of winning endings by 10.81 and 16.02 points, respectively. Both sizes passed the [qualification rules](training/rev2.md#what-qualifies).

[Rev 2 experiment tables](results/rev2-table.md) cover the training targets, architecture changes, endgames and NVIDIA tests, including the experiments we dropped.

In [4,032 timed Stockfish games](results/rev2-strength.md), 10M Book scored within one percentage point of Pawn. Blunder trailed both. [Changing the number of passes](results/rev2-passes.md) at inference hurt both sizes. Both continued to improve on [unseen positions](results/rev2-size.md#did-either-player-improve-on-positions-it-never-saw) as training grew to 10M.

After [full 1M schedules](results/rev2-size.md#three-sizes-after-a-full-1m-schedule), Holy Hell scored 56.02% against Book. The finished 10M Books scored 68.49% against 1M Holy Hell. The [scaling proposal](training/rev2-scaling.md) prioritizes one 180M Book pretraining run before testing [full-game self-play](training/rev2-selfplay.md). The [archive analysis](datasets/rev2-supply.md) covers the selection and first 500K teacher labels.

At [10M positions](results/rev2-replication.md), the 80/20 blend scored 61.20% against archive training at Blunder and 59.51% at Book. The [frozen recipe](training/rev2-confirmation.md) keeps ordinary Echo. Adding depth mixing scored 47.53% against the blend at Blunder and 52.99% at Book. These are development results.

[V63 at 5M](results/rev2-sweep.md) compared ten training recipes at two seeds each. Blunder with 80% L1-long policy scored 63.67% against archive Echo. With the same teacher, [28 learned skip weights](results/rev2-depth.md) earned 52.77% against ordinary Echo on 320 other opening families. That result qualified the design for the [two-size comparison](training/rev2-live.md#choosing-a-common-recipe-at-10m).

[BT4](results/rev2-teacher.md) chose stronger moves than L1-long on a 2,048-position panel. [Blunder learned more from L1-long](results/rev2-transfer.md) at this budget. Other tests covered [move regret](results/rev2-regret.md), [forecasting replies](results/rev2-forecast.md) and [outcomes versus shuffled outcomes](results/rev2-returns.md).

[V61](results/rev2-development.md) measured the effect of training on L1-long's policy over all legal moves. At 1M, this Blunder scored 65.53% against matched archive training and 12.01% against L1-long. The [first 5M results](results/rev2-first-seed.md) include checks on lopsided openings, longer lines and stalemates.

[V60](results/echo3.md) trained three 470,700-weight players from Blunder. Real outcomes improved held-out forecasts over shuffled results. Seeing the chosen move added no clear predictive benefit. The 512 games against Book and two endgame panels leave the release unchanged.

[V59](results/echo2-speed.md#v59-does-replay-help-at-one-million-positions) compared **two schedules for the same 469,398-weight Echo 2**. Across three matched seeds, early single passes plus replay cut fit time from 241 to 227 seconds. Move loss rose from 1.7810 to 1.7933. Replay won 94 games, drew 170 and lost 120. We kept full depth and skipped the four-hour run.

**Centered Echo 2 at 1M** · [V54](results/echo2.md#v54-does-it-work-on-three-new-seeds) favored it at 65,536 boards. At 1M it scored 49.80% against original Echo on the release schedule. Its change in move loss was small and uncertain.

Earlier reports use a locally trained Pawn unless they specify released Pawn. A top-move match on an ordinary board differs from solving every move in a puzzle. Public puzzles have informed earlier experiments.

## Training

[GPU measurements](results/rev2-cuda.md) · [Replay V63](training/rev2-play.md) · [Cost and latency](training/rev2-cost-checks.md) · [Confirmation rules](training/rev2-confirmation.md)

[Fresh training and replay](results/rev2-scaling.md) · [Self-play decisions](results/rev2-selfplay.md) · [Proposed learning experiment](training/rev2-selfplay.md)

[Rev 2 local trials](training/rev2.md) compare architectures, training targets and outcomes from completed games. The [GPU cost report](results/rev2-cuda.md#what-the-full-gpu-experiments-cost) covers the completed experiments. The [scaling plan](training/rev2-scaling.md) separates fresh positions from repeat visits. The [proposed budget](training/rev2-budget.md) uses both observed GPU speeds.

[How training works](training/training.md) · [Release selection](training/model-family.md) · [Self-play](results/outcome-pilot.md) · [Teachers](results/teachers.md) · [Run benchmarks](../benchmarks/README.md)

[Training curves](training/learning-curve.md) · [Peer-learning exercises](training/study.md) · [Proposed reply prediction](training/peer-future.md) · [Data sources](datasets/next-data.md)

## Datasets

[Opening suites](datasets/opening-suites.md) · [Prepare boards](datasets/data.md) · [Verified pools](datasets/reserve.md) · [Overlap, puzzles and endgames](datasets/quality.md)

The 200M pool includes the 180M pool. The V44 audit found 211 older blind positions in Blunder’s training pool under stricter placement matching. Use a fresh holdout for Blunder. Training counts belong to individual runs. Git contains the code, summaries and aggregate scores. The SSD holds the raw data, checkpoints, run logs and offline report. From the checkout, see `../work/v60/`, `../releases/v1.0.0/` and `../outputs/Googol-En-Passant.html`.
