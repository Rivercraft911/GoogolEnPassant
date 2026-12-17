![GoogolEnPassant](docs/figures/wordmark.svg)

# Googol En Passant

Our goal is grandmaster chess with **fewer than one million parameters**. First we want to beat [Pawn](https://github.com/d3xvn/pawn) with half its weights and no tree search. Echo uses 469,142 parameters and reads the board twice.

**[Sub-million benchmarks](docs/sub-million.md)** · [10M results](docs/echo-survival.md) · [Architecture](docs/architecture.md) · [Earlier experiments](benchmarks/README.md)

After 10M training positions Echo solved 6,290 of 10,000 puzzles. Our legal-move Pawn baseline solved 6,173 at the same position count. Another 102,400 positions brought Echo to 6,499 on average. Released Pawn solved 7,464 and L1-long solved 8,085 on our grader. Our puzzle goal is 9,500. We measure playing strength separately in games.

## Try a position

On an Apple silicon Mac with Python 3.11 or newer, use a matching, separately stored checkpoint.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
gep-play --arch compact-reply --base weights/compact-reply.safetensors --top 3
```

Set `--base` to your CompactReply checkpoint. Pass a quoted FEN with `--fen` to choose a position. Promotions use the queen move only. For the v4 package, use `gep-play --base weights/base-401-q4.safetensors`. Add `--peer weights/peer-401.safetensors` to try peer learning.

## Explore

- [Faster experiments](docs/fast-experiments.md) · Train 30 alternative move choosers in one pass and reuse puzzle inputs across checkpoints.
- [Can a second look improve EchoWorkspace?](docs/duel.md) Follow the distillation, top-two and self-play experiments.
- [How the players learn from one another](docs/training.md) · [Reinforcement learning trials](docs/outcome-pilot.md)
- [Prepare data](docs/data.md), review the [plan for 200M boards](docs/reserve.md), or read [what to study next](docs/study.md). Datasets and weights stay outside Git.
- Run `python -m unittest discover -s tests` to check the code.

Built with [MLX](https://github.com/ml-explore/mlx). The board and network code build on [Pawn](https://github.com/d3xvn/pawn) and [TinyPawn](https://github.com/Xtardy/tinypawn). Their [license notices](licenses/) are included.
