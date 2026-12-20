# Does Book improve against an opponent that searches?

The [additional games](../results/v64-suites.md) favored 30M Book against both search-free opponents. We specified this follow-up after seeing those games and the [move 30 comparison](../results/v64-switch.md), before playing these players against Stockfish. The engine differs from both neural opponents. It also contributed to the training archive, so its preferences may overlap with the targets.

## Matches

Reuse the 320 policy openings, with both colors and 320 distinct four-ply families. Preserve the 14-ply histories, immediate draw claims, half credit for draws and 320-ply limit after the opening. Use the [previous Stockfish 19 settings](../../benchmarks/results/v63-secondary-book.json) at both 64 and 1,024 requested nodes. The engine uses one thread, 1 MiB of hash, no tablebases and a fresh game for each move. Keep strength limiting off. The two node counts let us check whether a gain against a shallow search persists when Stockfish has more time to calculate.

Use the ordinary 10M, 30M and 60M players from the [main Book series](v64-local.md). All have 982,214 parameters and use two traversals, one network call and greedy move selection without search. Include L1-long and Pawn against the same Stockfish settings. The first four players cost 5,120 games at 10M and 30M. Add 1,280 games for the 60M player. No sealed positions or new training labels.

## Comparisons

The primary measure is the change in Book's score against the 1,024-node opponent, first from 10M to 30M and then from 30M to 60M. Report the same gains against the 64-node opponent. Show both scores for every player and paired gaps versus the two neural references. Use both colors within each of 20,000 bootstrap draws of whole opening families. Allow every unfinished game to score between zero and one. Check the binary, options, opening book, model weights, move histories and legal results.

Treat each setting separately. Scores against a common opponent can differ from direct play. These measurements cannot establish a human rating, a win against unrestricted Stockfish or a promotion. Keep them outside the scaling fits.

## Reproduce

Run the [CPU matches](../../benchmarks/reporting/v64_stockfish.py) with the [local shell setup](v64-local.md#local-reproduction) after completing the main evaluation for the same budget. Store all move histories under `$W/v64/engine-eval`. A file named `STOP` there interrupts this study. Rerunning with the same arguments reuses verified blocks.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_stockfish --work "$W" --through 30 --execute
V64_ENGINE_WORK="$W" V64_ENGINE_THROUGH=30 nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_stockfish
```

Use 60 for both budgets after the last fit. The second report replays all earlier games. Use the command without `--execute` to verify the scores without playing additional games.
