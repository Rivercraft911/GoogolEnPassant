# Benchmarks

[Training guide](../docs/training/README.md) · [Results by question](../docs/results/README.md) · [Experiment log](../docs/models/versions.md) · [Score files](results/)

## Book at 180M

To check the published results, run `python3 tools/check_results.py` from the repository root. It reads the [aggregate report](results/v65.json) and recomputes the scores from the win, draw and loss counts.

The [runbook](../docs/training/v65.md) covers the full experiment and its separate data directory. With the package installed on Apple silicon, these commands describe the inputs without launching a run.

```sh
python -m benchmarks.data.v65_inputs --help
python -m benchmarks.training.v65_book --help
python -m benchmarks.reporting.v65 --help
```

The [label checks](data/v65_inputs.py) and [training runner](training/v65_book.py) reuse the original 60M inputs and 45M optimizer checkpoint. The [report](reporting/v65.py) verifies the finished models before it [plays games](reporting/v65_games.py) and [scores development panels](reporting/v65_panels.py).

## Earlier experiments

The [first release report](../docs/results/v27-scale.md) has a [verified aggregate](results/v27-scale.json). The [V4 comparison](results/v4.md) explains the early peer learning scores. Other records cover [Echo distillation](results/v20-distillation.json) and [PassEcho](results/v23-references.json).

For [Echo 3](../docs/results/echo3.md#reproduce-locally), generate complete games, fit the three matched students and run paired matches and endgame checks. The [V60 aggregate](results/v60-outcomes.json) includes both endgame panels.

For [Rev 2](../docs/training/rev2.md), [build or audit the label cache](data/rev2_cache.py), [train matched players](training/rev2.py) and [play both colors](evaluation/rev2_matches.py). The [confirmation runner](training/rev2_confirm.py) takes one frozen recipe for Blunder and Book. [Grade each size](reporting/rev2_gate.py) after its games, puzzles and tablebase tests finish.

## Directory guide

| Folder | What you can do |
| --- | --- |
| [data](data/) | Check shard contents and assemble training pools. |
| [models](models/) | Inspect experimental Echo variants and candidate scoring heads. |
| [training](training/) | Run small training trials and measure throughput. |
| [evaluation](evaluation/) | Compare checkpoints on fixed boards and public puzzles. |
| [selfplay](selfplay/) | Play both colors, verify the games and learn from paired outcomes. |
| [reporting](reporting/) | Summarize training logs and plot progress locally. |

After installing the project, run modules from the repository root. These commands show the required inputs without starting a run.

```sh
python -m benchmarks.training.throughput --help
python -m benchmarks.training.scale_screen --help
python -m benchmarks.evaluation.family_eval --help
python -m benchmarks.evaluation.half_score --help
python -m benchmarks.evaluation.rev2_matches --help
python -m benchmarks.selfplay.paired_selfplay --help
```

For a [Stockfish comparison](../docs/training/rev2.md#additional-stockfish-comparison) supply `--stockfish PATH --nodes 64` or `--stockfish PATH --nodes 1024` in place of `--opponent`. Keep training data, checkpoints and game logs outside the checkout.

The optional [parallel architecture comparison](../docs/training/rev2-sprint.md#reproduce-the-local-checks) has a local preflight, GPU calibration and a separate tournament. The [Modal runner](training/rev2_modal.py) defaults to offline checks.

For the [BT4 and consequence trials](../docs/training/rev2-hybrid.md), use the [matched study runner](training/rev2_study.py). The [hybrid calibration](training/rev2_hybrid.py) and [5M cache preparation](training/rev2_labeling.py) have separate entry points. Both require an explicit execution flag for paid work.
