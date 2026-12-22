![Googol En Passant](docs/figures/banner.jpg)

# Googol En Passant

**Blunder, Book and Holy Hell** are three tiny looped transformers that play chess in your browser. Book is the middleweight at **982,214 parameters**.

**[Play chess](https://rivercraft911.github.io/GoogolEnPassant/)** · [Explore the network in 3D](https://rivercraft911.github.io/GoogolEnPassant/#inside) · [Compare the models](https://rivercraft911.github.io/GoogolEnPassant/#models) · [Browse the benchmarks](https://rivercraft911.github.io/GoogolEnPassant/#results)

Deven Joshi’s [Pawn](https://github.com/d3xvn/pawn) inspired this project. Blunder has **469,142 parameters**, just under half of Pawn’s 942,057. We trained Blunder three times on 10 million positions per run. Across [1,536 games against Pawn](docs/results/rev2-confirmation.md#how-strong-is-blunder-against-other-players), it won 294 and drew 682 for a **41.34%** score.

Each model sends the board through four transformer blocks, then feeds the result back through them once more. It scores the legal moves together and plays its top pick, all in one forward pass without searching a game tree.

Try [a mate in four](https://rivercraft911.github.io/GoogolEnPassant/#overview?puzzle=AF0s7) that Book solved and its teacher, [L1-long](https://github.com/KilroyHere/chess-nn), missed. Then [peek inside Book’s first move](https://rivercraft911.github.io/GoogolEnPassant/#inside?puzzle=AF0s7).

## How strong is Book?

With 10 million training positions per run, Book [played roughly even with Pawn](docs/results/rev2-confirmation.md#how-strong-is-book-against-other-players), which trained on 180 million. Book scored **50.49%** over 1,536 games (95% interval 48.70–52.25%).

After one pass through **180 million training positions**, Book played each opponent twice from each of 320 development openings, once with each color. A draw earns half a point.

| Opponent | Wins | Draws | Losses | Book’s score | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Pawn](https://github.com/d3xvn/pawn) | 247 | 287 | 106 | **61.02%** | 58.28–63.75% |
| Book trained on 60M positions | 188 | 343 | 109 | **56.17%** | 53.75–58.59% |
| [L1-long](https://github.com/KilroyHere/chess-nn) | 81 | 356 | 203 | **40.47%** | 37.97–42.97% |

Book solved **7,769 of 10,000** public ChessBench puzzles, including 298 that L1-long missed. A solution requires the entire line. Book gained 142 solutions over its 60M predecessor.

The two Books shared their first 45M training positions and optimizer history. The intervals resample opening families within one training seed. The win over the earlier Book was clear on these starts. The changes against Pawn and L1-long were smaller and uncertain. Grandmaster strength under a million parameters remains the goal. These games give us no human Elo rating.

[All 5,888 games by suite](docs/results/v65.md) · [Puzzles](docs/results/v65.md#puzzles-and-teacher-errors) · [Stockfish 19](docs/results/v65.md#stockfish-19) · [Raw scores](benchmarks/results/v65.json)

## Three sizes of Echo

| Player | Parameters | Training positions | Channels per square | Heads |
| --- | ---: | ---: | ---: | ---: |
| [Blunder](https://rivercraft911.github.io/GoogolEnPassant/#overview?model=blunder10) | 469,142 | 10M | 96 | 4 |
| [Book](https://rivercraft911.github.io/GoogolEnPassant/#overview?model=book180) | 982,214 | 180M | 144 | 6 |
| [Holy Hell](https://rivercraft911.github.io/GoogolEnPassant/#overview?model=holy1) | 9,882,134 | 1M | 480 | 20 |

All three run [the same four transformer blocks twice](docs/models/echo.md). The second pass updates the board representation before the network scores moves. The checkpoints above have different training budgets. For a size comparison, see [all three trained on the same million positions](docs/results/rev2-size.md#three-sizes-after-a-full-1m-schedule).

The [training recipe](docs/training/README.md) blends L1-long’s probabilities over legal moves with the archive’s probabilities in an 80/20 ratio. The archive also supplies a position value. At 10M positions, [three independent seeds](docs/results/rev2-confirmation.md) gave Blunder 59.90% and Book 61.20% against their respective archive-only controls.

## Check the results

With Python 3.11 or later, these commands work from a fresh checkout using the standard library.

```sh
git clone https://github.com/Rivercraft911/GoogolEnPassant.git
cd GoogolEnPassant
python3 tools/check_results.py
python3 tools/check_docs.py
```

The results script checks the published match totals, score bounds and puzzle counts. Replaying the games requires the original records and checkpoints. See the [project guide](docs/README.md) for the data and scope of each test.

## Run a model

[Download the three checkpoints](https://github.com/Rivercraft911/GoogolEnPassant/releases/tag/checkpoints-v65) or let the [JavaScript player](web/README.md) fetch the model you select. From the repository root, use Node.js 22 or later.

```sh
cd web
npm ci
npm run play -- book180
cd ..
```

Book’s first choice from the starting position is **1.d4**. See the [Python example](web/README.md) for MLX.

## Run the research code

The original model and training code use [MLX](https://github.com/ml-explore/mlx) on Apple silicon. From the checkout, install the package and inspect the evaluation commands.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m benchmarks.reporting.v65 --help
```

The [training record](docs/training/v65.md) lists the inputs, checkpoints, timings and commands used for Book. Training datasets, cached labels, optimizer states and individual game logs are excluded from this repository. The [benchmark guide](benchmarks/README.md) explains the other experiments.

[Source guide](src/gep/README.md) · [Experiment log](docs/models/versions.md) · [Results by study](docs/results/README.md)

### Original checkpoints

If you have an original V1 checkpoint and its matching JSON record, keep them together and substitute your checkpoint path below. The [family player](benchmarks/evaluation/family_play.py) prints the three highest-scoring moves. Pass a quoted FEN with `--fen` to choose a different board.

```sh
python -m benchmarks.evaluation.family_play /path/to/blunder.safetensors --top 3
```

## Origins

The board representation and network build on [Pawn](https://github.com/d3xvn/pawn) and [TinyPawn](https://github.com/Xtardy/tinypawn). See the [Pawn](licenses/Pawn.txt) and [TinyPawn](licenses/TinyPawn.txt) notices. The [first model family](docs/results/v27-scale.md) and [earlier architectures](docs/README.md#models) remain available for comparison.
