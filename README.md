![Googol En Passant](docs/figures/banner.jpg)

Can a chess player reach grandmaster strength with fewer than a million weights and one network call per move? Our targets include beating [Pawn](https://github.com/d3xvn/pawn) at half size and surpassing [L1-long](docs/results/sub-million.md) in games and complete puzzle lines.

[**Project guide**](docs/README.md) · [Results](docs/results/README.md) · [Training](docs/training/README.md) · [Experiment log](docs/models/versions.md) · [Code](src/gep/README.md)

## Current experiment

[Project update](docs/results/v64-update.md) · [180M data and timing](docs/results/v64-ready.md)

**[V65 · Book on 180M positions](docs/training/v65.md).** This local run extends Book from the 45M checkpoint saved before learning rate decay. The Mac prepares 120M additional teacher labels and performs 135M more training visits. The main test pairs it with the finished 60M player over 640 games.

## Last completed scale test

**[V64 · Scaling Book on fresh positions](docs/results/v64.md).** At 60M positions, the 982,214-weight Book scored **58.13% against Pawn, 38.98% against L1-long and 52.97% against 30M Book**. Each pairing used both colors on 320 development openings, one training seed and no search. [Opening suites](docs/results/v64-suites.md#the-final-doubling) · [Scaling forecasts](docs/results/v64-refit.md) · [Compute measurements](docs/results/v64-speed.md)

## Latest confirmed result

**V63 · Training on every legal move.** At 10M positions per model, Blunder scored **59.90%** and Book **61.20%** against matched archive training. Both solved more complete puzzles and converted more won endings. Each comparison used three independent seeds, 1,536 games and one network call per move. The experiments keep the V1 architecture and learn from an 80/20 mix of L1-long and archive move probabilities.

[Pretraining decision](docs/results/rev2-checkpoint.md) · [Independent results](docs/results/rev2-confirmation.md) · [Three sizes](docs/results/rev2-size.md#three-sizes-after-a-full-1m-schedule) · [Stockfish matches](docs/results/rev2-strength.md) · [Reasoning passes](docs/results/rev2-passes.md) · [Other experiments](docs/results/rev2-table.md)

## Version 1.0.0

These players use the original Echo. Each runs four shared board blocks twice and scores legal moves directly.

| Player | Parameters | Training positions | Full lines / 10,000 | Score vs Pawn |
| --- | ---: | ---: | ---: | ---: |
| Blunder | 469,142 | 61M | 6,879 | 48.83% |
| Book | 982,214 | 30M | 7,072 | 46.48% |
| Holy Hell | 9,882,134 | 1M | 5,196 | 16.41% |

The [earlier comparison](docs/results/sub-million.md) counted **7,464** complete lines for Pawn. The [current evaluator](docs/results/v64-recovery.md) counts 7,459. Compare players within the same evaluation. Our stretch goal is 9,500. [Release results](docs/results/v27-scale.md) · [Other small models](docs/results/sub-million.md)

## Try Echo

Use Apple silicon and Python 3.11 or later. Set `BUNDLE` to the local release folder. Weights and their matching JSON records stay together outside Git.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests
python -m benchmarks.evaluation.family_play "$BUNDLE/blunder.safetensors" --top 3
```

Use `book.safetensors` or `holyhell.safetensors` to switch players. Pass a quoted FEN with `--fen` to choose a position. Players promote to queens only.

## Working in the repository

[Source guide](src/gep/README.md) · [Benchmark commands](benchmarks/README.md) · [Training data](docs/datasets/rev2-supply.md) · [Aggregate scores](benchmarks/results/)

Run `python3 tools/check_docs.py` from the checkout to check local links, section headings and the experiment index. It also checks that every guide and result file is reachable from this page.

Built with [MLX](https://github.com/ml-explore/mlx). The board and network code build on Pawn and [TinyPawn](https://github.com/Xtardy/tinypawn). [License notices](licenses/)
