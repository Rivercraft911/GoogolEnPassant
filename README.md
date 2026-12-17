![GoogolEnPassant](docs/figures/wordmark.svg)

# GoogolEnPassant

Can a tiny chess player improve by reading the board twice? **CompactReply** reuses four transformer blocks and scores every legal move with 469,851 parameters. **Echo** adds a second read for each move and four scratch slots. Both fit below half of Pawn’s 942,057 parameters.

**[5M results](docs/at-5m.md)** · [3M results](docs/at-3m.md) · [Hard puzzles](docs/hard-puzzles.md) · [EchoWorkspace](docs/echo-workspace.md) · [2M comparison](docs/at-2m.md) · [10M experiment](docs/scaling.md) · [Architecture](docs/architecture.md) · [Earlier results](benchmarks/README.md)

At five million training boards, CompactReply solved **5,776** of 10,000 puzzles, Echo solved **5,754** and our matched Pawn solved **5,467**. Over 384 games each against matched Pawn, Echo scored 54.2% and CompactReply scored 54.0%. These results use one training seed. [Released Pawn](https://huggingface.co/d3xvn/pawn) trained on 180 million positions and solved 7,464. Our goal is 9,500.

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

- [Faster experiments](docs/fast-experiments.md) · Train 30 alternative move choosers in one pass and reuse puzzle inputs across checkpoints.
- [Can a second look improve EchoWorkspace?](docs/duel.md) Follow the distillation, top-two and self-play experiments.
- [How the players learn from one another](docs/training.md) · [Reinforcement learning trials](docs/outcome-pilot.md)
- [Prepare data](docs/data.md), review the [plan for 200M boards](docs/reserve.md), or read [what to study next](docs/study.md). Datasets and weights stay outside Git.
- Run `python -m unittest discover -s tests` to check the code.

Built with [MLX](https://github.com/ml-explore/mlx). The board and network code build on [Pawn](https://github.com/d3xvn/pawn) and [TinyPawn](https://github.com/Xtardy/tinypawn). Their [license notices](licenses/) are included.
