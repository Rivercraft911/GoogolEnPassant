# V61. Can game outcomes tell Blunder when to disagree?

**Four finishes gave better advice than one. They still failed to beat Blunder’s own choice.** On two proposed moves per position, the most useful signal was the board value after one reply. Training on that signal gave a small, uncertain lift in unrestricted games.

[Study design](../training/rev2.md#how-to-test-consequence-labels) · [Measurements and hashes](../../benchmarks/results/v61-consequences.json) · [Ordinary training](rev2-development.md)

## First check the advice

Take one decision from each of 4,096 self-play games. Half had twelve pieces or fewer. Offer the favorite moves of the two released players. When both agreed, offer Blunder’s runner-up as the alternative. After forcing a move, let Blunder continue against either Blunder or Book, sampling moves at temperature 0.65. Only the data generator plays continuations.

Use one opponent to choose a move. Score it on actual finishes against the other opponent, then swap their roles. Split ties equally. We kept the 4,092 decisions with all sixteen finishes available, or 65,472 games. The table shows gains in expected game points relative to always picking Blunder’s favorite. One percentage point means one additional point per hundred decisions.

| How to choose | Gain with one sample | Gain with four | 95% interval for four |
| --- | ---: | ---: | ---: |
| Value after one reply | +0.354 pp | +0.509 pp | +0.214 to +0.801 |
| Value after eight plies | +0.177 pp | +0.461 pp | +0.150 to +0.773 |
| Terminal result | −0.523 pp | +0.034 pp | −0.296 to +0.383 |

Repeating each finish four times improved the terminal rule by 0.557 points per hundred, with a paired 95% interval of +0.392 to +0.724. It still trailed the one-reply rule with four samples by 0.474 points per hundred. The intervals resample decisions separately within each material group. The original value estimates already reflect engine supervision.

For context, restricting **L1-long** to the same two moves gave +0.550 points per hundred over Blunder (+0.309 to +0.791). Its unrestricted favorite was available in 3,705 of the original 4,096 pairs. The four-finish rule trailed L1 by 0.515 points per hundred (−0.842 to −0.181). These are small conditional differences. Neither side can pick other moves in this comparison.

## Then play freely

Start from the 469,142-weight Blunder trained on 61M boards. Update the network once on the original 4,096 decisions, with one continuation per move and rival. For a control, give the learner the opposite preference of the same strength. Keep the frozen policy as a reference in both updates. Use the same two training orders. All players then play greedily with one network call per move.

Each score below is against the frozen parent on 128 development openings, both colors and both shuffles, for 512 games. Intervals resample openings after averaging colors and shuffles.

| Label | Points | 95% interval | Reversed labels | Paired lift over reversed |
| --- | ---: | ---: | ---: | ---: |
| Value after one reply | 52.83% | 49.80–55.86% | 51.07% | +1.76 pp |
| Value after eight plies | 51.46% | 48.63–54.30% | 51.27% | +0.20 pp |
| Terminal result | 51.46% | 48.34–54.59% | 51.56% | −0.10 pp |

The largest lift over reversed labels had a 95% interval of −2.34 to +5.86 points. None of these updates established an advantage. Both the original and reversed targets sometimes changed play for the better on these starts. Measuring only the original target would miss that.

## Give exact credit in endgames

Separately, update the same released parent on 44,855 four-piece positions with exact results. Training covered six material groups. The 512 V60 extra cases cover two others. The opponent uses tablebase replies. Each model makes its own moves with the neural network alone.

| Training objective | Wins converted / 256 | Draws held / 256 | Score vs parent |
| --- | ---: | ---: | ---: |
| Frozen parent | 187 | 256 | |
| Maximize total probability of all best moves | 189 | 256 | 50.20% |
| Give each best move the same target probability | 180 | 256 | 47.75% |

These are means over two shuffles. The first update gained 0.78 percentage points on conversion with an interval of −1.95 to +3.52. With all draws already held, this test has no room to show better defense. It gives little reason to add this update to the main recipe.
