# How Echo chooses a chess move

A move such as `e2e4` has two endpoints. Echo makes a first estimate from their square representations, then adjusts that score using information from the rest of the board. It evaluates every legal candidate in parallel. The board stays in its original position throughout the calculation.

```mermaid
flowchart LR
    F["Position"] --> X["64 square vectors"]
    X --> A["Block 1"] --> B["Block 2"] --> C["Block 3"] --> D["Block 4"]
    D -- "After pass 1" --> A
    D -- "After pass 2" --> H["Final board"]
    H --> V["Position value"]
    H --> Q["Two reads per move"]
    H --> M["Endpoint score"]
    Q --> M
    M --> P["Highest legal score"]
```

## Read the board

The [encoder](../../src/gep/board.py) flips ranks and swaps colors when Black moves, so both sides play up the board. Each token combines a piece or empty square, its location, castling rights and the en passant file.

Book starts with 144 numbers per square. Its six attention heads combine learned information about relative positions with visibility along ranks, files and diagonals. Each of four [transformer blocks](../../src/gep/models/backbone.py) updates all 64 vectors. The second pass runs those four blocks again on the updated vectors, sharing the same parameters. The two passes give eight block applications in one call.

| Echo model | Parameters | Channels | Attention heads | Feed-forward width |
| --- | ---: | ---: | ---: | ---: |
| Blunder | 469,142 | 96 | 4 | 192 |
| Book | 982,214 | 144 | 6 | 304 |
| Holy Hell | 9,882,134 | 480 | 20 | 1,024 |

The [size definitions](../../benchmarks/models/widen.py) use the [same scoring head](../../src/gep/models/echo.py). The [Rev 2 constructor](../../benchmarks/models/rev2.py) sets up the implementation used for the latest experiments.

## Score a candidate

1. **Direct score.** Project the starting and ending squares into two 32-number vectors. Their scaled dot product gives the first score.
2. **First read.** Form two queries from the pair of squares. Each gathers a weighted summary of the board. Four additional learned queries gather summaries shared by every candidate.
3. **Exchange.** Each query receives a transformation of the other query’s summary. Both updates use the same matrix.
4. **Second read.** The updated queries can attend to the four shared summaries as well as the 64 squares. A small network uses this evidence to adjust the direct score.

The model also predicts a value for the position. At play time, the [evaluator](../../benchmarks/evaluation/rev2_matches.py) selects the highest-scoring legal move. The from–to encoding gives all promotions on the same squares one score, so the model always promotes to a queen.

An attention map shows which vectors contributed to a read. It cannot tell us that the network anticipated a specific reply. The [longer puzzle tests](../results/v65.md#puzzles-and-teacher-errors) measure whether the player can find the rest of a line after each reply is actually played.

## Controls

With one checkpoint, compare the default against `use_slots=False` to remove shared scratch space while keeping the exchange. Then set `rounds=1` to remove the exchange and second read too. Calling the model with `refine=False` returns the direct policy while preserving the diagnostic logits. All controls leave the value prediction unchanged.

These switches measure reliance on each pathway at inference. To measure a benefit during learning, train matched controls from scratch. Repeated board blocks and a second read cost compute even when they reuse weights. Parameter count alone cannot predict speed or playing strength.

[Echo 2 experiments](../results/echo2.md) let each move's score depend on the other legal choices. The released players use the independent scores described above.

[Back to models](../README.md#models)
