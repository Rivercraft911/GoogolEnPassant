![GoogolEnPassant · Can a tiny chess player learn from its peers?](docs/figures/wordmark.svg)

# GoogolEnPassant

Three small chess players study the same positions in different orders. Then each one learns from the other two. Can they teach each other something useful when we take away the engine scores?

Each player stays under a million parameters. It reads the board once and ranks legal moves without searching a game tree.

**Start here** · [Training](docs/training.md) · [Architecture](docs/architecture.md) · [Results](benchmarks/README.md) · [What to read next](docs/study.md)

The latest run averaged **44.94%** on 10,000 full puzzle lines after scaling up ordinary training. Peer learning reached **45.09%**. The extra tactical module reached **47.97%**, but its move probabilities got worse on ordinary boards. We still have ground to cover against Pawn at **74.64%**.

## Try a position

On an Apple silicon Mac with Python 3.11 or newer, unpack the separate weights in `weights/` and run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
gep-play --base weights/base-401-q4.safetensors --top 3
```

Add `--peer weights/peer-401.safetensors` to try the peer student. Pass a quoted FEN with `--fen` to choose a position. Promotions use the queen move only.

## Explore

- Open [the 90-second walkthrough](docs/walkthrough.html) locally, then [try three real disagreements](docs/Peer-lab.html).
- [Prepare data](docs/data.md) or [train all three players](docs/training.md#run-it). Datasets, caches and weights stay outside Git.
- Run `python -m unittest discover -s tests` to check the code.

Built with [MLX](https://github.com/ml-explore/mlx). The board and network code build on [Pawn](https://github.com/d3xvn/pawn) and [TinyPawn](https://github.com/Xtardy/tinypawn). Their [license notices](licenses/) are included.
