# Book against Stockfish 19

**60M Book scored 69.45% at 64 nodes and 37.19–37.34% at 1,024 nodes.** It scored higher than Pawn and lower than L1-long at both settings. The last doubling raised Book’s score by about five percentage points against the stronger search. The smaller change at 64 nodes remains uncertain.

[Match design](../training/v64-stockfish.md) · [Through 30M](../../benchmarks/results/v64-stockfish-30m.json) · [Through 60M](../../benchmarks/results/v64-stockfish-60m.json) · [Direct games between the neural players](v64-suites.md)

## Two search budgets

Each cell covers 640 games from the same 320 policy openings with both colors. The 982,214-parameter Book players use two passes through four shared blocks, seed 6411. All five neural players chose greedily in a single forward call. Stockfish used one thread and started a fresh search on every move. The node counts are requests per move.

| Player | 64 nodes, W / D / L | Score | 1,024 nodes, W / D / L | Unfinished | Score bounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Book 10M | 206 / 372 / 62 | 61.25% | 26 / 325 / 286 | 3 | 29.45–29.92% |
| Book 30M | 274 / 325 / 41 | 68.20% | 37 / 339 / 262 | 2 | 32.27–32.58% |
| Book 60M | 290 / 309 / 41 | 69.45% | 46 / 384 / 209 | 1 | 37.19–37.34% |
| Pawn | 227 / 356 / 57 | 63.28% | 27 / 311 / 301 | 1 | 28.52–28.67% |
| L1-long | 371 / 260 / 9 | 78.28% | 79 / 392 / 164 | 5 | 42.97–43.75% |

All 3,200 games at 64 nodes finished. At 1,024 nodes 12 games reached the 320-ply cap after the opening. Each draw earns half a point. The score bounds count each unresolved game as a loss at the low end and a win at the high end.

## Paired gaps in percentage points

| First player minus second | 64 nodes | 95% interval | 1,024 nodes | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Book 30M minus Book 10M | +6.95 | +3.67 to +10.16 | +2.34 to +3.13 | −0.78 to +6.33 |
| Book 30M minus Pawn | +4.92 | +1.56 to +8.20 | +3.59 to +4.06 | +0.31 to +7.27 |
| Book 30M minus L1-long | −10.08 | −12.97 to −7.19 | −11.48 to −10.39 | −14.84 to −7.19 |
| Book 60M minus Book 10M | +8.20 | +4.92 to +11.41 | +7.27 to +7.89 | +4.30 to +10.86 |
| Book 60M minus Book 30M | +1.25 | −1.72 to +4.22 | +4.61 to +5.08 | +1.56 to +8.05 |
| Book 60M minus Pawn | +6.17 | +2.89 to +9.45 | +8.52 to +8.83 | +5.55 to +11.80 |
| Book 60M minus L1-long | −8.83 | −11.72 to −5.94 | −6.56 to −5.63 | −9.61 to −2.58 |

Intervals use 20,000 paired draws of the 320 opening families and include the possible scores of unfinished games. The greater search budget cuts the number of wins sharply for every player. Book's gain there includes 24 fewer losses and 11 more wins at 30M. Compared with 30M, the 60M player recorded 53 fewer losses, 45 more draws, nine more wins and one fewer unfinished game.

These are familiar development openings and one training trajectory. The same Stockfish family contributed to the archive. A score against either restricted search budget does not measure human rating or strength against full Stockfish.
