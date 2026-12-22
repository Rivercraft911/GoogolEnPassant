# Echo in the browser

The [three inference checkpoints](https://github.com/Rivercraft911/GoogolEnPassant/releases/tag/checkpoints-v65) run on the visitor’s device. [models.json](models.json) lists the file size, SHA-256 digest, training budget and architecture of each one. There is no inference server.

## Check a move

Use Node.js 22 or later in this directory.

```sh
npm ci
npm run play
npm run play -- blunder10 '5r1k/pp3rp1/2p3Rp/5p1Q/8/1P1PR2P/P1q2PPK/8 w - - 0 29'
```

The first command after installation prints Book’s five highest-ranked opening moves. The runner accepts `blunder10`, `book180` and `holy1` and an optional six-field FEN. It fetches the requested file once and verifies it before loading. To check all three, run `npm run weights` and `npm test`.

## From a FEN to a score

1. [Chess.js](https://github.com/jhlywa/chess.js) supplies legal moves. The [encoder](src/encoder.js) orients the board for the side to move and constructs visibility masks. As in the Python player, model promotions use queens.
2. The [transformer](src/transformer.js) applies four blocks twice. A [WebAssembly SIMD kernel](scripts/kernel.mjs) computes the large matrix products. The [JavaScript implementation](src/weights.js) handles the other layers and can run the projections on its own.
3. [Echo](src/echo.js) scores each candidate and reads the board twice. The highest score chooses the move. The displayed percentages are move preferences among legal moves. They do not estimate the probability of winning.
4. The [visualizer](src/display.js) reads the same forward pass. Only the displayed channel volumes use signed eight-bit samples. The original weights stay in float32.

The [parity tests](checks/inference.test.mjs) compare legal move probabilities, the top move, value, and selected internal activations against [MLX readings](checks/mlx.json) on ten positions per model. They cover castling, en passant and promotions for both colors. Floating-point reductions can differ across runtimes, particularly on close choices. The [published benchmark](../docs/results/v65.md) used the original CPU player.

## Python checkpoints

Download a matching `.json` and `.safetensors` pair from the [release](https://github.com/Rivercraft911/GoogolEnPassant/releases/tag/checkpoints-v65). Keep the filenames unchanged in a separate directory. After [installing the project](../README.md#run-the-research-code), run the following from the repository root on Apple silicon, adjusting the path to the file.

```python
from pathlib import Path

import chess
import mlx.core as mx

mx.set_default_device(mx.cpu)
from benchmarks.training.rev2 import load_model
from gep.board import legal_moves, predict

model = load_model(Path("book-180m.safetensors"))
board = chess.Board()
scores, flips = predict(model, [board])
moves = legal_moves(board, flips[0])
_, move = max(moves, key=lambda pair: scores[0, pair[0]])
print(board.san(move))
```

You should see `d4` for Book 180M. The accompanying metadata describes inference only. It contains no optimizer state.
