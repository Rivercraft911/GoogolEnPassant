# How often would extra information change a move?

We checked two possible reasons to change Book before scaling. Both checks use earlier training or development records. No player was fitted or entered into new games.

## Does pairing the source and destination of a reply matter?

**Averaging over legal replies reversed one of 6,144 decisions by at least 0.025 expected points each way at both search budgets.** A separate search allowing any reply separated those two moves by only 0.020 points. Keep the existing move scorer for the next scale test.

The [V25 training set](move-edits.md) deliberately selected equal numbers of apparent mistakes, well-supported choices and other cases. Each board offered two candidate moves and two opponent replies legal after either move. The old loss compared two known replies. A score formed by adding the source and destination scores can always separate two distinct replies by at least one square. Of the 5,380 positions after a candidate move where that loss was active, just 58 also allowed both ways of exchanging the replies’ destinations.

For a broader test, we asked L1-long for its full distribution over legal replies after each candidate. We kept the total probability for each source square and each destination square, then reconstructed the maximum-entropy distribution over the same legal moves. This is the distribution with additive source and destination logits that best fits L1-long. The reconstruction received the exact totals and the legal reply mask. Book would have to learn its own summaries and never generates a list of replies during play.

| Across 12,288 positions after a candidate move | Changed favorite reply |
| --- | ---: |
| Multiply source and destination probabilities, then mask illegal moves | 948 |
| Fit the same source and destination totals on the legal moves | 146 |

We checked two ways to compare the original candidates using Stockfish 19 scores from the original mover's perspective.

* **Take the favorite reply.** At 16,384 nodes per forced continuation the two methods reversed 20 strict rankings. An unrestricted search after each candidate separated them by at least 0.05 expected points in eight cases. Three favored the full distribution's choice and five favored reconstruction.
* **Average over every legal reply.** Require a lead of at least 0.025 expected points for one candidate with the original probabilities and for the other with reconstruction. Five cases passed at 4,096 nodes and one repeated in the same direction at 16,384.

For the average we bounded each ungraded reply between zero and one point. The largest possible change in a candidate’s mean is the total variation distance between its two reply distributions. That bound alone ruled out 4,811 pairs. We scored the remaining pairs until either verdict was certain for every possible assignment of the remaining points. We then graded every legal reply on all five positive screens from scratch at both budgets. All five matched the bounded calculation.

These two-move comparisons measure the importance of reply probabilities under this teacher and this selection of boards. They cannot tell us whether a new learned attention mechanism would help Book predict better moves in unrestricted games.

[Reply measurements](../../benchmarks/results/v64-repr-replies.json) · [Reconstruction](../../benchmarks/evaluation/v64_repr.py) · [Bounds](../../benchmarks/evaluation/v64_repr_soft.py)

## Does the same board need a different move when it repeats?

**One of 860 repetition draws showed a persistent conflict across all three search budgets.** There was more evidence for a training problem. In 223 draws, the move Book played and a promising alternative both looked good on the first visit. A filter requiring a large initial error would miss those cases.

We replayed the [10M Book development matches](rev2-laws.md) against Pawn and L1-long. Five seeds played both colors from 96 starts in 50 opening families. Each Book had 982,214 weights and used one greedy network call. The referee immediately claimed available draws.

In all 860 repetition draws, Book faced a familiar position on its final turn. The input and legal choices matched an earlier turn after the opening. The network sees the pieces, castling rights and en passant file. The two visits can differ in repetition history and the halfmove clock. In 431 games a claim became available immediately after Book's move. In the rest it took the opponent's reply.

| 10M Book vs | Games | Repetition draws | Strong alternative on last visit | Same alternative good on first visit | Conflicts at both budgets |
| --- | ---: | ---: | ---: | ---: | ---: |
| L1-long | 960 | 407 | 89 | 87 | 3 |
| Pawn | 960 | 453 | 159 | 154 | 1 |
| Both | 1,920 | 860 | 248 | 241 | 4 |

We forced every available move at both visits and graded the resulting positions from Book's perspective. Promotions followed Book's queen-only convention. A move counted as good if it was less than 0.05 expected points below the best grade for that visit. A strong alternative had to be a different move scoring at least 0.80 on the last visit at both budgets. Of the 241 cases where the same alternative was good on the first visit, just 11 offered a gain of at least 0.10 over Book's move on that visit at both budgets.

We screened at 4,096 nodes per choice. We rechecked a game at 16,384 when no move was good on both visits, any later score reached 0.80 or the played move lost at least 0.05 between visits. For an action conflict to persist, the sets of good choices had to remain disjoint within each budget. Each visit also needed a good choice that worked across budgets. We inspected surviving conflicts at 65,536 nodes and repeated the tests with move history cleared while keeping both clocks.

The one surviving conflict disappeared when we cleared the move history. These are finite searches on existing games, including 836 distinct combinations of side and move sequence among 860 draws. An earlier change could remove the second visit entirely. A high score after an alternative gives no guarantee that Book would convert the win. Repeated starts and selected draws limit generalization.

[History measurements](../../benchmarks/results/v64-repr-history.json) · [Scoring](../../benchmarks/evaluation/v64_repr_history.py)

## Can Book win after changing the first move?

**Book won 86 of 209 selected draws after changing a single move.** Another way of picking that move won 76. The difference in game score was +2.15 percentage points, with a paired 95% interval from −2.35 to +6.28. Both methods sometimes found a winning route. We have little evidence that ranking moves by the second visit helped.

We [froze the choices](../../benchmarks/results/v64-repr-branch-plan.json) before playing. Among the 223 draws with two good first moves, 209 offered a third. All three moves had to be within 0.05 of the best first-visit grade at both budgets.

* The **targeted** move had the highest minimum second-visit score among the good alternatives. It had to score at least 0.80 twice.
* The **matched** third move came closest to the targeted move's first-visit grades. Selection ignored later grades, though 201 of these controls also met the 0.80 threshold later.

We forced one move on the first visit, then resumed the same two frozen players without search. All 627 games finished. Every original continuation reproduced the recorded draw move for move. Each score below counts draws as half.

| Opponent | Cases | Targeted W/D/L | Score | Matched W/D/L | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| L1-long | 82 | 29/52/1 | 67.07% | 21/60/1 | 62.20% |
| Pawn | 127 | 57/67/3 | 71.26% | 55/70/2 | 70.87% |
| Both | 209 | 86/119/4 | 69.62% | 76/130/3 | 67.46% |

Both alternatives won in 49 cases. Exactly one won in 64 cases, including 18 against L1-long. A useful follow-up would test whether Book can learn which equally promising line it is more likely to convert.

We resampled 48 four-ply opening families 20,000 times, keeping all seeds, seats and rivals together. Selection used hindsight about draws and strong alternatives. These scores cannot estimate how often changing moves during ordinary play would help. Keep all cases from this diagnostic out of training.

### Replay cost

One CPU worker played 12,268 policy moves in 39.09 seconds, about 314 per second. Policy calls including board preparation took 37.32 seconds. Applying neural moves and checking the rules took 1.54 seconds. Total wall time was 64.52 seconds, including 21.82 seconds verifying the source and preparing the sample. This excludes the earlier offline searches. These short continuations, typically 22 plies for either intervention, have a different cost profile from whole games.

The 795 policy batches averaged 15.4 decisions against a cap of 64. Of the 11,313 model decisions after either intervention, 985 repeated a previous input to the same model with the same side and move order. All repeated choices agreed. These are opportunities for reuse. We did not time a cache.

[Replay results and timings](../../benchmarks/results/v64-repr-branches.json) · [Selection](../../benchmarks/data/v64_repr_branches.py) · [Play and verification](../../benchmarks/evaluation/v64_repr_branches.py)

## Reproduce the checks

From the checkout with the original external drive attached, use the environment in the work directory. The scripts run serially on CPU. Stockfish uses one thread, a fresh search state per grade and the last unbounded WDL update. The referee honors immediate draw claims. All caches stay under `work/v64/repr`. The scripts check the V63 and V64 stop files.

```sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD/../work/v64/repr"
mkdir -p "$TMPDIR"
P=../work/.venv/bin/python
for module in data.v64_repr evaluation.v64_repr evaluation.v64_repr_soft reporting.v64_repr \
              evaluation.v64_repr_history reporting.v64_repr_history \
              data.v64_repr_branches evaluation.v64_repr_branches reporting.v64_repr_branches
do
    nice -n 18 "$P" -B -m "benchmarks.$module" --work ../work || exit 1
done
for report in v64-repr-replies.json v64-repr-history.json
do
    cmp "$TMPDIR/$report" "benchmarks/results/$report" || exit 1
done
```

Compare the `games` digest and the `all` section of `v64-repr-branches.json` with the [original report](../../benchmarks/results/v64-repr-branches.json). Wall times vary. The report uses the first timing receipt, and subsequent runs preserve separate receipts.
