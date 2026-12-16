![GoogolEnPassant](docs/figures/wordmark.svg)

# GoogolEnPassant

Can a tiny chess player improve by reading the board twice? **CompactReply** reuses four transformer blocks and scores every legal move with 469,851 parameters. **Echo** adds a second read for each move and four scratch slots. Both fit below half of Pawn’s 942,057 parameters.

**[Half-size results](docs/half.md)** · [10M experiment](docs/scaling.md) · [Architecture](docs/architecture.md) · [Earlier results](benchmarks/README.md)

After one million training boards, CompactReply solved 4,665 of 10,000 public puzzles and Echo solved 4,620. Our matched Pawn controls solved 3,451 and 3,428. The [released Pawn](https://huggingface.co/d3xvn/pawn) trained on 180 million positions solved 7,464. Our goal is 9,500.

## Try a position

On an Apple silicon Mac with Python 3.11 or newer, use a matching, separately stored checkpoint.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
gep-play --arch compact-reply --base weights/compact-reply.safetensors --top 3
```

The v6 download includes matching weights. Pass a quoted FEN with `--fen` to choose a position. Promotions use the queen move only. For the v4 package, use `gep-play --base weights/base-401-q4.safetensors`. Add `--peer weights/peer-401.safetensors` to try peer learning.

## Explore

- Open the [90-second walkthrough](docs/walkthrough.html) locally, then [try three real student disagreements](docs/Peer-lab.html).
- [Prepare data](docs/data.md), review the [new 10M reserve](docs/reserve.md), follow the [v4 training guide](docs/training.md), or read [what to study next](docs/study.md). Datasets and weights stay outside Git.
- Run `python -m unittest discover -s tests` to check the code.

Built with [MLX](https://github.com/ml-explore/mlx). The board and network code build on [Pawn](https://github.com/d3xvn/pawn) and [TinyPawn](https://github.com/Xtardy/tinypawn). Their [license notices](licenses/) are included.
