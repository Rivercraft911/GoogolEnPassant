# How many passes should Echo use?

**Use two passes with the 10M checkpoints.** Both sizes solved more puzzles and converted more winning endings at the depth they learned. Doubling the number of block applications from eight to sixteen cost Book 20.57 percentage points of conversion and Blunder 22.66.

[Protocol](../training/rev2-passes.md) · [Fixed models and openings](../../benchmarks/results/v63-passes-plan.json) · [Development panels](../../benchmarks/results/v63-passes-panels.json)

Each of the three fits per size saw 10M positions with the 80% L1-long and 20% archive policy. Book has 982,214 parameters and Blunder has 469,142. A pass means one traversal of the same four board blocks. We changed only the number of traversals at inference. Even at four passes the player receives a single board and picks a legal move in one network call without search.

## Puzzles and endgames

Each row averages three fitted models. All settings use the same 8,192 ordinary boards, 10,000 public puzzle lines, 256 winning endings and 256 drawn endings. Move agreement uses the best recorded archive moves, counting ties. Win conversion requires finishing the game. These are development cases. The [independent 10M test](rev2-confirmation.md) used different cases.

| Player | Passes | Move agreement | Complete puzzles | Wins converted | Draws held |
| --- | ---: | ---: | ---: | ---: | ---: |
| Book | 1 | 42.46% | 53.78% | 48.18% | 100% |
| Book | **2** | **53.38%** | **73.40%** | **79.95%** | 100% |
| Book | 3 | 51.81% | 71.38% | 68.49% | 100% |
| Book | 4 | 49.02% | 67.30% | 59.38% | 100% |
| Blunder | 1 | 38.81% | 47.82% | 46.48% | 99.87% |
| Blunder | **2** | **51.52%** | **69.25%** | **72.66%** | 100% |
| Blunder | 3 | 48.99% | 64.57% | 66.02% | 100% |
| Blunder | 4 | 44.67% | 57.36% | 50.00% | 100% |

From two passes to three, Book converted 526 wins across all fits instead of 614. The change was −11.46 percentage points (95% paired interval −15.49 to −7.42). Blunder went from 558 wins to 507, a change of −6.64 points (−10.55 to −2.86). Intervals resample starting positions with all three seeds together.

## Could a player learn when to stop?

The third pass sometimes solved a line that two passes missed. It lost more solutions than it gained in every fit. These counts cover 30,000 attempts at the same 10,000 cases per size.

| Change at three passes | Book | Blunder |
| --- | ---: | ---: |
| Newly solved lines | 962 | 1,100 |
| Previously solved lines lost | 1,567 | 2,503 |
| Net change | −605 | −1,403 |
| Change in solution rate | −2.02 pp | −4.68 pp |
| 95% interval on change | −2.38 to −1.65 | −5.11 to −4.24 |

Even perfect hindsight about which fixed depth to use for each complete line could add only 3.21 points to Book and 3.67 to Blunder when choosing between two and three passes. Choosing per move or retraining the network would be different tests. A practical rule would have to recognize the useful cases before the answer was known, then beat the two-pass player in fresh games at a stated cost per move.
