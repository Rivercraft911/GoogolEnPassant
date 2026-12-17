![Googol En Passant](docs/figures/banner.jpg)

Can a chess player reach grandmaster strength with fewer than a million weights and one network call per move? Our targets include beating [Pawn](https://github.com/d3xvn/pawn) at half size and surpassing [L1-long](docs/results/sub-million.md) in games and complete puzzle lines.

[**Start here**](docs/README.md) · [Every experiment](docs/models/versions.md) · [Training](docs/training/training.md) · [Code](src/gep/README.md)

## Latest experiment

**V60 · Learning from whole games.** Experimental Echo 3 trained on 21,539 decisions from 207 self-play games. It scored 52.34% against Book, compared with Blunder’s 46.48% on the same openings. The early endgame gain disappeared on a larger panel. [Results and controls](docs/results/echo3.md)

## Version 1.0.0

These players use the original Echo. Each runs four shared board blocks twice and scores legal moves directly.

| Player | Parameters | Training positions | Full lines / 10,000 | Score vs Pawn |
| --- | ---: | ---: | ---: | ---: |
| Blunder | 469,142 | 61M | 6,879 | 48.83% |
| Book | 982,214 | 30M | 7,072 | 46.48% |
| Holy Hell | 9,882,134 | 1M | 5,196 | 16.41% |

Released Pawn solved **7,464** public ChessBench lines after about 180M training positions. Our stretch goal is 9,500. Holy Hell had only a short trial. [Release results](docs/results/v27-scale.md) · [Other small models](docs/results/sub-million.md)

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

Built with [MLX](https://github.com/ml-explore/mlx). The board and network code build on Pawn and [TinyPawn](https://github.com/Xtardy/tinypawn). [License notices](licenses/)
