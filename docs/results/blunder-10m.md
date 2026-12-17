# Where Blunder improved at 10M

Blunder solved **6,093 of 10,000** public ChessBench puzzles after 10M training positions. It gained 992 lines and lost 577 compared with its 5M checkpoint. The net gain was 415 puzzles, with a paired 95% interval of 338 to 492.

| Player | Training positions | First move correct | Full line correct | Full line at 1600+ | Full line at 2000+ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blunder | 5M | 6,971 | 5,678 | 1,100 | 329 |
| Blunder | 10M | 7,310 | 6,093 | 1,206 | 358 |
| Earlier Echo | 10M | 7,425 | 6,290 | 1,342 | 410 |
| Earlier local Pawn | 10M | 7,313 | 6,173 | 1,279 | 385 |
| Released Pawn | ~180M | 8,300 | 7,464 | 1,812 | 569 |

For each puzzle solved by just one checkpoint, we counted where the other first went wrong. First moves accounted for 308 of the 415 extra solves. Later moves accounted for 107. On the 3,778 puzzles rated 1600 or higher the split was much closer, with 51 extra solves from first moves and 55 from later moves.

**Blunder and local Pawn got almost the same number of first moves right.** On puzzles that only one solved, Blunder gained five on first moves and lost 85 on later moves. The overall gap of 80 puzzles is uncertain. The paired interval for Blunder minus local Pawn runs from −164 to +3. Against released Pawn, Blunder trailed by 1,371 solves.

## Why compare two Echo runs?

Both use 469,142 parameters, just under half of Pawn's 942,057. Earlier Echo finished its 10M schedule with the learning rates near zero. Blunder was still at full rates on a [61M schedule](../training/model-family.md). The runs also used different seeds, data and batch sizes. The 197-solve gap cannot isolate the effect of any one change.

We checked all 10M training rows shared by the two earlier local players. Piece placements matched solver positions in 59 puzzles. Allowing one move from each side of the comparison and including reflections raised that count to 281. Removing those puzzles left Blunder at 5,940 of 9,719, earlier Echo at 6,117 and local Pawn at 6,004. The gap to Echo persisted. This check cannot exclude deeper transpositions or shared game history.

## What happened in games?

We replayed 768 games with 64 openings per opponent, both colors and both checkpoints. Draws counted half. Blunder's score rose from 41.02% to 47.66% against local Pawn and from 23.83% to 31.25% against released Pawn. Against earlier Echo it went from 45.70% to 45.31%. The mean change across opponents was +4.56 percentage points, with a 95% interval of −0.52 to +9.51. These random starts give no reliable Elo estimate.

V48 uses 20,000 paired resamples of whole puzzles or openings. Intervals cover these fixed players on a reused benchmark, with no adjustment for multiple comparisons or variation across training seeds. The analysis leaves V27 selection unchanged.

[Paired results, optimizer settings and overlap counts](../../benchmarks/results/v48-progress.json) · [All results](../README.md#results)
