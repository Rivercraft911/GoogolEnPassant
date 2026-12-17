![Googol En Passant](docs/figures/banner.jpg)

**Can we beat [Pawn](https://github.com/d3xvn/pawn) with half the parameters and no tree search?** Echo uses 469,142 weights. It reads the board twice, then gives each legal move a second look. Our long-term goal is grandmaster strength under one million parameters.

[Model family](docs/training/model-family.md) · [Latest experiment](docs/results/scale-screen.md) · [How Echo works](docs/models/echo.md) · [Training](docs/training/training.md) · [Results](docs/results/sub-million.md) · [Source guide](src/gep/README.md) · [All docs](docs/README.md)

## Where we stand

After [10 million training positions](docs/results/echo-survival.md), Echo solved **6,290 of 10,000** ChessBench puzzles. Our legal-move Pawn baseline solved 6,173 at the same training size. Another 102,400 positions brought Echo to 6,499 on average across three training orders.

Released Pawn solved **7,464** on our grader. L1-long solved **8,085**. Our target is 9,500. A solve requires the full line. We measure playing strength separately in [paired games](docs/results/at-5m.md).

## Try Echo

Use an Apple silicon Mac with Python 3.11 or newer. Keep checkpoints outside the checkout.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests
gep-play --arch echo --base /path/to/echo.safetensors --top 3
```

Supply your own Echo checkpoint. Pass a quoted FEN with `--fen` to choose a position. The player promotes to queens only.

[Prepare data](docs/datasets/data.md) · [Run experiments](benchmarks/README.md) · [Inspect benchmark records](benchmarks/results/)

Built with [MLX](https://github.com/ml-explore/mlx). The board and network code build on [Pawn](https://github.com/d3xvn/pawn) and [TinyPawn](https://github.com/Xtardy/tinypawn). See the [license notices](licenses/).
