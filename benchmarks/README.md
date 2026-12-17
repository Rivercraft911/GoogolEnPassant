# Benchmarks

Start with the [first release report](../docs/results/v27-scale.md) and [verified aggregate](results/v27-scale.json). The [v4 comparison](results/v4.md) explains how to read the early peer learning scores. The [results directory](results/) also covers [Echo distillation](results/v20-distillation.json) and [PassEcho](results/v23-references.json).

For [Echo 3](../docs/results/echo3.md#reproduce-locally), generate complete games, fit the three matched students and run paired matches and endgame checks. The [V60 aggregate](results/v60-outcomes.json) includes both endgame panels.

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
python -m benchmarks.selfplay.paired_selfplay --help
```

Keep training data, checkpoints and game logs outside the checkout.
