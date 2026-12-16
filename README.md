![GoogolEnPassant · Can a tiny chess player learn from its peers?](docs/figures/wordmark.svg)

# GoogolEnPassant

Can a tiny chess player spend a little longer thinking without growing a bigger network? Our smallest contender reads the board twice with the same four transformer blocks. It has **531,258 parameters** and ranks legal moves without searching a game tree.

**[10M experiment](docs/scaling.md)** · [Architecture](docs/architecture.md) · [Eight blank slots](docs/deliberate.md) · [Earlier results](benchmarks/README.md)

The current experiment gives five players the same ten million boards, including two Pawn controls. Our stretch goal is 9,500 full solutions on the 10,000 public puzzles. Released Pawn solved 7,464 after training on 180 million positions. We measure our own Pawn baselines at the smaller budget.

At the [first 500,000-board checkpoint](docs/scaling.md#first-500k-checkpoint), Reply solved 4,102 full puzzle lines and Compact solved 3,507. The stronger of our early Pawn controls solved 2,537. The comparison is still early.

## Try a position

On an Apple silicon Mac with Python 3.11 or newer, use a matching, separately stored checkpoint.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
gep-play --arch compact --base runs/compact/model-500000.safetensors --top 3
```

Pass a quoted FEN with `--fen` to choose a position. Promotions use the queen move only. For the v4 package, use `gep-play --base weights/base-401-q4.safetensors`. Add `--peer weights/peer-401.safetensors` to try peer learning.

## Explore

- Open the [90-second walkthrough](docs/walkthrough.html) locally, then [try three real student disagreements](docs/Peer-lab.html).
- [Prepare data](docs/data.md), follow the [v4 training guide](docs/training.md), or read [what to study next](docs/study.md). Datasets and weights stay outside Git.
- Run `python -m unittest discover -s tests` to check the code.

Built with [MLX](https://github.com/ml-explore/mlx). The board and network code build on [Pawn](https://github.com/d3xvn/pawn) and [TinyPawn](https://github.com/Xtardy/tinypawn). Their [license notices](licenses/) are included.
