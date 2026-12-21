# Googol En Passant project update

*21 December 2026 UTC*

**Book now beats Pawn on our larger development benchmark.** It has
982,214 weights and picks each move in one network call without search.
After 60 million training positions it scored [58.13% against Pawn and
38.98% against L1-long](v64-suites.md#the-final-doubling), with 640
games per opponent and half credit for draws. It converted 233 of 256
winning endings. On the [same 10,000 puzzle lines](v64-recovery.md),
Book solved 7,627, Pawn 7,459 and L1-long 8,085. Against
[Stockfish 19](v64-stockfish.md), it scored 69.45% at 64 search nodes per
move and about 37.3% at 1,024. Only Stockfish searched. These results
describe one training seed and give us no reliable human Elo yet.

Our biggest confirmed improvement came from changing what the models
learn about each legal move. We mixed 80% L1-long move probabilities
with 20% archive probabilities. Across three seeds at 10 million positions,
[Blunder and Book](rev2-confirmation.md) scored 59.90% and 61.20% against
their archive-only counterparts. Book scored [58.33% against the smaller
Blunder](rev2-size.md) directly. Our 9.9-million-weight reference, Holy
Hell, beat Book at one million positions each. It has only had that
short pilot with this recipe.

**The proposed 180-million-position Book run never started.** The
[released Pawn](v27-scale.md) had already trained on about that many
positions. We set [a local stopping point](../training/v64-local.md)
at 60 million for Book to measure the benefit of scaling first. We selected
[all 180 million rows](../datasets/rev2-supply.md#selection-for-a-180m-run),
generated and checked teacher labels for 60 million and finished
[six Book schedules](v64.md#scaling-book) on the Mac.
The last doubling gave Book 52.97% against the 30-million
player. Three [scaling projections](v64-refit.md) put its score against
L1-long at roughly 40–48% at 180 million. The [SSD audit](v64-ready.md)
found all the remaining source files. Preparing the final 120 million
labels would take about seven hours. The earlier [Modal experiments](rev2-cuda.md#what-the-full-gpu-experiments-cost)
cost $36.20 before credits. This phase has stayed local.

L1-long had [about 21 times as many training visits](v64-gap.md) as
60M Book. We want to close the gap and improve on its mistakes.
From ten million to 60 million positions, it gained [346 puzzle solutions
on lines L1-long solves and lost 16 on its misses](v64-recovery.md).
[A larger teacher](rev2-transfer.md), [extra attention heads](v64-attention.md)
and [more passes](v64-depth.md) each fell short of the [55% direct
score we chose for changing recipes](v64.md#when-to-change-the-training-recipe).
[Self-play](v64-rl.md) scored 50.31% against its
starting model. [Adding a third pass at 45 million](v64-late.md) reached
7,710 solutions at 60 million, a gain of 83 including 24 on lines
L1-long missed. It scored 40.47% against L1-long and 50.55% against
standard Book. [Repeating 10 million boards three times](v64-replay.md)
scored 49.84% against 30 million fresh boards. We're now
[comparing Blunder with Book](../training/v64-size.md) at equal data
budgets using fresh boards and two reasoning passes.
