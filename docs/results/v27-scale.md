# Googol En Passant · Overnight results

**Blunder (Echo)** was selected for the long run. The choice used ordinary positions and Stockfish rescoring. We kept public puzzle results and matches separate from selection.

| Player | Weights | Training | Full lines | Hard | Change vs Pawn | Games vs Pawn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blunder (Echo) | 469,142 | 61M | 6,879 | 1,584 | -585 | 48.83% |
| Book (Echo) | 982,214 | 30M | 7,072 | 1,689 | -392 | 46.48% |
| Holy Hell (Echo) | 9,882,134 | 1M | 5,196 | 945 | -2,268 | 16.41% |

Pawn in this table is the released 942,057-weight player trained on 180M positions. Each match score includes half a point per draw. The three new players have different training budgets. The short Holy Hell test measures early learning only.

Across 18 training runs, the optimizer processed 121,500,000 examples in 8.84 hours of updates. These totals count repeated examples across variants and seeds. Shared prefixes count once. We verified 767,283 puzzle decisions and replayed 2,688 match games.

## 1M training positions

| Model | Seeds | Loss | Hit rate | Engine / 100 | Boards/s | Lines / 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blunder (Streams) | 3 | 1.9778 | 40.78% | 47.69 | 4,503 | 4,870.3 |
| Blunder (Echo) | 3 | 1.9814 | 40.75% | 47.38 | 4,709 | 4,841.7 |
| Blunder (Hinge) | 3 | 2.0038 | 39.93% | 47.30 | 5,991 | 4,764.0 |
| Blunder (Staged) | 3 | 1.9949 | 40.30% | 47.18 | 6,033 | 4,850.7 |
| Blunder (Once) | 3 | 2.0185 | 39.67% | 47.13 | 8,404 | 4,677.7 |
| Local Pawn | 1 | 2.0566 | 38.62% | 46.40 | 6,298 | 4,026 |

Selected Echo. Compared with Streams, the engine score difference was -0.31 points per 100 boards (paired 95% interval -0.81 to +0.18).

## 5M training positions

| Model | Seeds | Loss | Hit rate | Engine / 100 | Boards/s | Lines / 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blunder (Streams) | 2 | 1.8201 | 45.31% | 49.40 | 4,454 | 5,592.5 |
| Blunder (Echo) | 2 | 1.8259 | 45.14% | 49.13 | 4,698 | 5,549.0 |
| Local Pawn | 1 | 1.8511 | 44.85% | 48.80 | 6,229 | 5,345 |

Selected Echo. Compared with Streams, the engine score difference was -0.26 points per 100 boards (paired 95% interval -0.75 to +0.23).

## Puzzle benchmarks

Each entry requires the full prescribed line, accepting equivalent final checkmates. First counts the opening decision alone. Hard starts at 1600 and expert at 2000. The same public puzzles have appeared in earlier evaluations.

| Player | Training | Seed | Full / 10,000 | First | Hard / 3,778 | Expert / 1,855 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Echo | 10M | ref | 6290 | 7425 | 1342 | 410 |
| Original legal Pawn | 10M | ref | 6173 | 7313 | 1279 | 385 |
| Released Pawn | 180M | ref | 7464 | 8300 | 1812 | 569 |
| Blunder (Echo) | 61M | 2701 | 6879 | 7873 | 1584 | 494 |
| Blunder (Echo) | 50M | 2701 | 6691 | 7779 | 1469 | 442 |
| Blunder (Echo) | 40M | 2701 | 6616 | 7662 | 1442 | 448 |
| Book (Echo) | 30M | 2701 | 7072 | 8001 | 1689 | 547 |
| Blunder (Echo) | 30M | 2701 | 6338 | 7439 | 1351 | 410 |
| Book (Echo) | 20M | 2701 | 6530 | 7562 | 1465 | 462 |
| Blunder (Echo) | 20M | 2701 | 6128 | 7220 | 1330 | 414 |
| Book (Echo) | 10M | 2701 | 6438 | 7568 | 1389 | 437 |
| Blunder (Echo) | 10M | 2701 | 6093 | 7310 | 1206 | 358 |
| Book (Echo) | 5M | 2701 | 5902 | 7145 | 1189 | 361 |
| Blunder (Echo) | 5M | 2701 | 5678 | 6971 | 1100 | 329 |
| Blunder (Echo) | 5M | 2702 | 5420 | 6743 | 1038 | 320 |
| Local Pawn | 5M | 2701 | 5345 | 6686 | 988 | 306 |
| Blunder (Streams) | 5M | 2701 | 5702 | 6947 | 1103 | 325 |
| Blunder (Streams) | 5M | 2702 | 5483 | 6807 | 1041 | 311 |
| Book (Echo) | 1M | 2701 | 4844 | 6230 | 825 | 229 |
| Blunder (Echo) | 1M | 2701 | 4892 | 6319 | 826 | 228 |
| Blunder (Echo) | 1M | 2702 | 4754 | 6159 | 816 | 230 |
| Blunder (Echo) | 1M | 2703 | 4879 | 6290 | 787 | 212 |
| Blunder (Hinge) | 1M | 2701 | 4850 | 6261 | 806 | 230 |
| Blunder (Hinge) | 1M | 2702 | 4768 | 6255 | 766 | 202 |
| Blunder (Hinge) | 1M | 2703 | 4674 | 6158 | 743 | 195 |
| Holy Hell (Echo) | 1M | 2701 | 5196 | 6580 | 945 | 263 |
| Blunder (Once) | 1M | 2701 | 4744 | 6174 | 753 | 206 |
| Blunder (Once) | 1M | 2702 | 4603 | 6073 | 756 | 219 |
| Blunder (Once) | 1M | 2703 | 4686 | 6160 | 773 | 212 |
| Local Pawn | 1M | 2701 | 4026 | 5552 | 641 | 167 |
| Blunder (Staged) | 1M | 2701 | 4960 | 6362 | 808 | 218 |
| Blunder (Staged) | 1M | 2702 | 4751 | 6158 | 834 | 226 |
| Blunder (Staged) | 1M | 2703 | 4841 | 6260 | 800 | 196 |
| Blunder (Streams) | 1M | 2701 | 4866 | 6298 | 817 | 218 |
| Blunder (Streams) | 1M | 2702 | 4830 | 6245 | 824 | 234 |
| Blunder (Streams) | 1M | 2703 | 4915 | 6310 | 825 | 229 |

## Games from paired openings

| Player | Training | Opponent | Wins | Draws | Losses | Score | Paired 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blunder (Echo) | 61M | Original Echo | 52 | 48 | 28 | 59.38% | 53.91% to 64.84% |
| Blunder (Echo) | 61M | Original legal Pawn | 41 | 67 | 20 | 58.20% | 53.12% to 63.28% |
| Blunder (Echo) | 61M | Released Pawn | 35 | 55 | 38 | 48.83% | 42.58% to 55.08% |
| Book (Echo) | 30M | Original Echo | 57 | 56 | 15 | 66.41% | 60.94% to 71.48% |
| Book (Echo) | 30M | Original legal Pawn | 59 | 53 | 16 | 66.80% | 61.72% to 71.88% |
| Book (Echo) | 30M | Released Pawn | 28 | 63 | 37 | 46.48% | 40.62% to 52.34% |
| Book (Echo) | 10M | Original Echo | 32 | 74 | 22 | 53.91% | 49.22% to 58.98% |
| Book (Echo) | 10M | Original legal Pawn | 34 | 69 | 25 | 53.52% | 47.66% to 59.38% |
| Book (Echo) | 10M | Released Pawn | 20 | 48 | 60 | 34.38% | 28.12% to 40.62% |
| Blunder (Echo) | 10M | Original Echo | 33 | 50 | 45 | 45.31% | 39.06% to 51.56% |
| Blunder (Echo) | 10M | Original legal Pawn | 39 | 44 | 45 | 47.66% | 40.62% to 54.69% |
| Blunder (Echo) | 10M | Released Pawn | 17 | 46 | 65 | 31.25% | 25.39% to 37.11% |
| Blunder (Echo) | 5M | Original Echo | 28 | 61 | 39 | 45.70% | 40.23% to 51.17% |
| Blunder (Echo) | 5M | Original legal Pawn | 24 | 57 | 47 | 41.02% | 35.16% to 46.88% |
| Blunder (Echo) | 5M | Released Pawn | 8 | 45 | 75 | 23.83% | 18.75% to 28.91% |
| Blunder (Streams) | 5M | Original Echo | 27 | 51 | 50 | 41.02% | 35.55% to 46.48% |
| Blunder (Streams) | 5M | Original legal Pawn | 28 | 55 | 45 | 43.36% | 37.50% to 49.22% |
| Blunder (Streams) | 5M | Released Pawn | 10 | 43 | 75 | 24.61% | 19.14% to 30.47% |
| Holy Hell (Echo) | 1M | Original Echo | 14 | 53 | 61 | 31.64% | 25.78% to 37.50% |
| Holy Hell (Echo) | 1M | Original legal Pawn | 9 | 55 | 64 | 28.52% | 23.44% to 33.98% |
| Holy Hell (Echo) | 1M | Released Pawn | 5 | 32 | 91 | 16.41% | 12.11% to 21.09% |

Engine points estimate the mover’s expected score on 1,024 fixed development positions at 4,096 nodes per choice. Archive hits count ties at the highest recorded score on 8,192 boards. Unscored moves count as misses. Intervals resample boards, puzzles or whole opening pairs. They omit variation from retraining and selection among alternatives.

[Model definitions and selection protocol](https://github.com/Rivercraft911/GoogolEnPassant/blob/main/docs/training/model-family.md)
