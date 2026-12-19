# What did the timed Stockfish games measure?

**Book and Pawn were within six rating points on this test.** At 10M positions, Book scored 72.66% against the three Stockfish settings. Pawn scored 73.18% and L1-long scored 85.50%. The fitted difference between Book and Pawn was −6 points with a paired 95% interval of −49 to +37. The [direct matches](rev2-confirmation.md) also put Book close to Pawn and behind L1-long.

These numbers compare players under one engine setup. They cannot establish a FIDE, Chess.com or Lichess rating. [Stockfish's calibration](https://github.com/official-stockfish/Stockfish/wiki/UCI-Protocol-and-Stockfish-Commands#uci_elo) uses a different clock. The behavior of the weakened opponent also matters.

[Protocol and reproduction](../training/rev2-strength.md) · [Aggregate results](../../benchmarks/results/v63-strength.json)

## Seven players, 576 games each

The two 10M players use the same four Echo blocks twice and train on 80% L1-long and 20% archive move probabilities. Each neural player selected its top legal move from a single network call without search. Only Stockfish searched. All 4,032 games finished within the limit. Draws scored half.

| Player | Parameters | Training visits | Wins | Draws | Losses | Score | Fitted rating | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1-long | 981,889 | 1.27B | 427 | 131 | 18 | 85.50% | 2,318 | 2,285–2,354 |
| Pawn | 942,057 | 180M | 327 | 189 | 60 | 73.18% | 2,150 | 2,119–2,180 |
| Book | 982,214 | 10M | 313 | 211 | 52 | 72.66% | 2,143 | 2,110–2,177 |
| V1 Book | 982,214 | 30M | 289 | 225 | 62 | 69.70% | 2,109 | 2,078–2,140 |
| Blunder | 469,142 | 10M | 254 | 222 | 100 | 63.37% | 2,040 | 2,010–2,071 |
| V1 Blunder | 469,142 | 61M | 256 | 217 | 103 | 63.28% | 2,039 | 2,008–2,070 |
| V1 Holy Hell | 9,882,134 | 1M | 84 | 258 | 234 | 36.98% | 1,764 | 1,734–1,794 |

Visits describe each student's training. They exclude the work to produce labels. V1 Holy Hell saw a tenth of the positions shown to the two new players. Its result cannot separate model size from training budget.

## How the opponent's setting mattered

Each cell covers 192 games. Stockfish 19 used one thread, a 16 MiB hash, a fresh game state at each move and a requested 50 ms to think. It averaged about 88,900, 96,000 and 99,100 nodes per move at the three settings. Results can vary with the hardware, time available and move choices of the limited-strength engine.

| Player | 1,600 | 1,900 | 2,200 | Rating difference from Pawn (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| L1-long | 94.01% | 89.58% | 72.92% | +168 (+123 to +217) |
| Pawn | 86.20% | 74.22% | 59.11% | Reference |
| Book | 86.72% | 72.40% | 58.85% | −6 (−49 to +37) |
| V1 Book | 81.25% | 68.49% | 59.38% | −40 (−85 to +4) |
| Blunder | 76.56% | 68.23% | 45.31% | −110 (−152 to −68) |
| V1 Blunder | 78.13% | 68.23% | 43.49% | −111 (−157 to −66) |
| V1 Holy Hell | 48.96% | 36.98% | 25.00% | −385 (−423 to −348) |

The rating solves for the expected average score against the three settings. All seven players saw both colors of the same 96 starts, split equally between realistic, balanced and chaotic openings. Each opening had one assigned seed per new player. Resampling whole openings 20,000 times within suites kept colors, levels and players paired. Intervals reflect variation across openings conditional on the fitted players and the recorded games. The differences were calculated before rounding.

## Draws by repetition

The players claimed 1,226 draws by repetition. On **487 of those games**, full-strength Stockfish preferred a different move on the weakened engine’s last turn and gave the engine an expected score of at least 0.80. This check kept the actual game history. On a separate check we removed the repetition history from the final board. That left the neural player with an expected score of at most 0.20 in 618 games. Both flags occurred in 482 games.

| Player | Repetitions | Behind without history | Strong engine alternative | Both flags |
| --- | ---: | ---: | ---: | ---: |
| L1-long | 113 | 40 | 32 | 31 |
| Pawn | 166 | 85 | 63 | 63 |
| Book | 181 | 86 | 72 | 71 |
| V1 Book | 197 | 96 | 80 | 80 |
| Blunder | 182 | 93 | 69 | 68 |
| V1 Blunder | 182 | 86 | 66 | 65 |
| V1 Holy Hell | 205 | 132 | 105 | 104 |

At the 2,200 setting alone, the engine had a strong alternative in 36 repetition draws against Book and 35 against Pawn. The effect is substantial for both. These draws help explain why a performance estimate against weakened Stockfish may travel poorly to other opponents. A score from 16,384 nodes cannot establish the outcome after the alternative move. Every draw retains its half point. Use the direct paired games to decide between players.

[Review method](../training/rev2-strength.md#check-draws-by-repetition) · [Counts by level](../../benchmarks/results/v63-strength-repetitions.json)
