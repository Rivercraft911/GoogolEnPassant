![Googol En Passant](docs/figures/banner.jpg)

**Can we beat [Pawn](https://github.com/d3xvn/pawn) with half the parameters and no tree search?** Blunder uses 469,142 weights. It reads the board twice, then gives each legal move a second look. Our long-term goal is grandmaster strength under one million parameters.

[First release](docs/results/v27-scale.md) · [Model family](docs/training/model-family.md) · [How Echo works](docs/models/echo.md) · [Training](docs/training/training.md) · [Source guide](src/gep/README.md) · [All docs](docs/README.md)

## Version 1.0.0

Book led our three players on puzzles. Blunder scored 35 wins, 55 draws and 38 losses against released Pawn. That match was too close to call.

| Player | Parameters | Training positions | Puzzles solved / 10,000 | Score vs released Pawn |
| --- | ---: | ---: | ---: | ---: |
| Blunder | 469,142 | 61M | 6,879 | 48.83% |
| Book | 982,214 | 30M | 7,072 | 46.48% |
| Holy Hell | 9,882,134 | 1M | 5,196 | 16.41% |

Released Pawn solved **7,464** full ChessBench lines after about 180M positions. Our target is 9,500. We have used these public puzzles in earlier experiments. Each match used 64 openings in both colors with half a point per draw. Holy Hell only had a short trial. See the [full results](docs/results/v27-scale.md) for uncertainty intervals and the [earlier comparisons](docs/results/sub-million.md) for L1-long.

## Try Echo

Use an Apple silicon Mac with Python 3.11 or newer. Keep checkpoints outside the checkout.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests
python -m benchmarks.evaluation.family_play /path/to/v1.0.0/blunder.safetensors --top 3
```

Keep the weights and matching JSON file together. The release also includes `book.safetensors` and `holyhell.safetensors`. Weights stay outside Git. Pass a quoted FEN with `--fen` to choose a position. The players promote to queens only.

[Prepare data](docs/datasets/data.md) · [Run experiments](benchmarks/README.md) · [Inspect benchmark records](benchmarks/results/)

Built with [MLX](https://github.com/ml-explore/mlx). The board and network code build on [Pawn](https://github.com/d3xvn/pawn) and [TinyPawn](https://github.com/Xtardy/tinypawn). See the [license notices](licenses/).
