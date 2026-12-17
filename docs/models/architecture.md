# What the player sees

This page explains the v4 base and its two optional modules. For the later five-player experiment, see [scaling to 10M](../training/scaling.md) and [how eight blank slots work](deliberate.md).

A token is a short list of numbers representing a square. Every move can ask about all 64 square tokens, including squares far from its destination. A latent state is the smaller list of numbers the player keeps for one possible move.

```mermaid
flowchart LR
    A["64 squares<br/>side to move faces up"] --> B["8 transformer blocks<br/>96 numbers per square"]
    B --> C["Source and destination<br/>for each legal move"]
    B --> D["Value estimate"]
    C --> E["Move score + soft<br/>reply summary"]
    E --> F["Rank legal moves"]
    B --> G["Optional module<br/>reads the same board twice"]
    C --> G
    G --> F
```

The transformer mixes 16 learned relative position maps with four visibility maps computed from blockers on the board. Each of its eight blocks has four attention heads. The main move score comes from comparing the origin and destination. Two attention queries then summarize possible reply origins and destinations. The value output estimates the position’s promise. We take the highest scoring legal move.

## Two ways to use extra thinking time

```mermaid
flowchart TD
    M["One legal candidate"] --> H["96-number hidden state"]
    H --> R["Read the board and update the state"]
    R -->|"Same weights, second read"| R
    R --> P["Peer player"]
    R --> T["Tactical player"]
    P --> P1["One learned change to the move score"]
    T --> T1["Can I mate now?"]
    T --> T2["Can they mate on their turn?"]
    T --> T3["Did I give check?"]
```

| Player | Total parameters | What changes |
| --- | ---: | --- |
| Base | 906,363 | A single network learns policy and value. |
| Peer | 982,971 | A 76,608-parameter module learns what two other players would choose. |
| Shared tactical | 996,410 | A 90,047-parameter module predicts three consequences from one state. |

The modules are alternatives. Each reuses its own weights for the second read. The peer module starts with just the two contextual square tokens. The tactical one also receives handcrafted inputs about both kings, lines of attack and control of squares. Check is only a training target. Separate mate and risk predictions can adjust the final score.

A reread can combine clues that were far apart on the board. It never pushes a piece or constructs a new board. Two reads give no guarantee of two-ply foresight. An [inference comparison](../../benchmarks/results/v4.md) turns off the second read while keeping all trained weights fixed.

## How the approaches differ

| Player | What teaches it? | How does it pick a move? |
| --- | --- | --- |
| [Pawn](https://github.com/d3xvn/pawn) | Stockfish preferences on 180 million Lichess positions in the reported run | Its 8-layer, width-96 transformer compares origin and destination across 4,096 slots. We use its greedy mode for comparison. |
| [TinyPawn / David](https://github.com/Xtardy/tinypawn) | Engine supervision | A related compact transformer adds relative position and visibility information. Our backbone adapts this design. |
| GoogolEnPassant | Engine supervision followed by separate peer and tactical experiments | Scores legal candidates and reads square features again within the network. |
| [AlphaZero](https://arxiv.org/pdf/1712.01815#page=3) | Search visit counts and outcomes from self-play | A [residual convolutional network](https://www.davidsilver.uk/wp-content/uploads/2020/03/alphazero-science_compressed.pdf#page=18) guides Monte Carlo tree search over actual future positions. |

The main difference from AlphaZero is **where new information comes from**. AlphaZero tries continuations. Our peer students compress guesses that already exist. Search can also act as a training teacher while the final player stays small and search-free.

[Training](../training/training.md) · [Source](../../src/gep/) · [Results](../../benchmarks/results/v4.md)

[Back to models](../README.md#models)
