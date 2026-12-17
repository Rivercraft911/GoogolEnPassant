# Which changes should reach Blunder?

Three experiments revisited the 469,142-weight Echo trained on 10M positions. Each tested a different reason why a player might miss a good move. We kept the [V27 training comparison](../training/model-family.md) independent.

## V28. Can the other moves expose a bad favorite?

A 1,120-weight network learned when to switch to the second choice. It saw the distribution over legal moves, including alternatives that start or finish on the same squares. It trained on 85,839 ordinary positions, using the difference in expected game points after forcing the top two moves. Echo stayed frozen.

The correction changed 108 decisions on 3,523 boards scored at 8,192 search nodes per move. Sixteen choices gained at least 0.05 expected points. Twenty-one lost at least that much. Across the full panel, the change was **−0.022 expected points per 100 boards** with a paired 95% interval of −0.140 to +0.092. On another 4,096 ordinary positions, the number of matches with a best recorded move fell from 2,072 to 2,062.

We kept the original player. [The controls and a diagnostic on the top eight moves](../../benchmarks/results/v28-counterfactual.json) suggest teaching the comparison with more alternatives.

## V29. What deserves a third pass?

We trained 96 numbers to adjust how much of the change between the first two passes to keep. An equal-sized control learned to rescale only the final state. Both saw the same 8,192 training positions.

| Player | Weights | Loss on 8,191 separate boards | Full lines / 10,000 | Hard / 3,778 |
| --- | ---: | ---: | ---: | ---: |
| Original Echo | 469,142 | 1.66116 | 6,290 | 1,342 |
| Rescale final state | 469,238 | 1.66141 | 6,287 | 1,340 |
| Adjust change between passes | 469,238 | 1.66126 | 6,300 | 1,337 |

The extra ten solves came from 59 gains and 49 losses. The paired 95% interval ran from ten fewer solves to thirty more. Reinvesting early exits in a third pass on the closest decisions produced [6,260 full solves](../../benchmarks/results/v29-depth.json).

High first-pass confidence was much rarer on ordinary boards than on puzzle turns. Computing an extra move distribution to check confidence increased estimated arithmetic by 2.51% on ordinary boards. A [195-weight confidence predictor](../../benchmarks/results/v29-confidence.json) saved an estimated 0.29% there. We did not measure a latency gain.

## V30. Can a player tell good decisions from lucky replies?

We replayed 78,587 sampled decisions in 5,120 games. For each sampled continuation move we subtracted its average log probability under the exact policy from its observed log probability. The correction averages to zero before the draw. We fitted the coefficient on 1,024 games and tested it on 4,096 other games.

Variation in the training labels fell **5.14%** on the second set. Using those labels to choose a move gained an estimated 0.28 points per 100 over raw results. The 95% interval ran from −0.24 to +0.79. A cleaner signal alone has yet to demonstrate better play.

A separate replay of 192 games tested how much credit to give a move when the other three games from its opening went badly. Using 49% of the other games’ average and 51% of a draw reduced estimated variation in the update by 12.8% within openings. The interval ran from −4.1% to +23.0%. A fresh training comparison is warranted.

The [measurements](../../benchmarks/results/v30-credit.json) record the two tests separately. The [reference functions](../../benchmarks/selfplay/credit.py) exclude the move being trained from its own correction. They require independent samples and a coefficient chosen on separate games.
