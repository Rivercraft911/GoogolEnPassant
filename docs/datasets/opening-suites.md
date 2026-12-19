# Three ways to start a match

For the next data comparison, see the [new openings for the 30M trial](rev2-scale-openings.md). The original suites below were used at 10M.

Can two players handle a familiar line, turn an equal position into a win and recover when both sides have played strange moves? Keep three separate scores. Each match begins with a recorded sequence of legal moves from the initial position. The players swap colors on every start.

## Why change the openings?

The first development book had 64 starts after eight random legal plies and 64 after twelve plies sampled from the original Blunder. In the first group, 22 starts were already more than 150 centipawns from equal, including one forced mate. In the second, 20 were outside that range. The median absolute evaluations were 93 and 92 centipawns. Swapping colors helps with side bias. A position where both players can easily win with White still tells us little about their relative strength.

We kept the [original Rev 2 test](../training/rev2.md#what-qualifies) intact. These new suites are additional comparisons, fixed before training the final pairs. Each size plays the same 128 positions per suite, each with three matched pairs of players. That gives 768 games per suite at each size.

## What is in each suite?

| Suite | Source | Plies | Maximum allowed advantage | Median absolute score | Four-ply groups |
| --- | --- | ---: | ---: | ---: | ---: |
| Realistic | Named opening lines | 10–22 | 125 cp | 42 cp | 63 |
| Balanced | Other named lines | 10–23 | 25 cp | 11 cp | 48 |
| Chaotic | Random legal moves | 8 | 150 cp | 52.5 cp | 128 |

A centipawn (cp) is one hundredth of a pawn on the engine's evaluation scale. The limits apply to both 16,384 and 131,072 nodes. The medians use the higher budget. In these suites Stockfish 19 runs **only to evaluate the starting positions**, with one thread, a fresh game for each query and 16 MiB of hash. Neither score is available to a match player. A small evaluation does not guarantee a draw or an easy defense.

The two named suites use the [Lichess opening collection](https://github.com/lichess-org/chess-openings/tree/48a8c0e733facfdc9a3723fe882e51ec28014074), released under [CC0](https://github.com/lichess-org/chess-openings/blob/48a8c0e733facfdc9a3723fe882e51ec28014074/COPYING.txt). The source holds 3,865 named lines. We considered lines of 10–26 plies and took the narrowest evaluation band first. Each named suite includes 25 or 26 lines from each of the five ECO volumes. This favors variety over human frequency. No two selected named lines reach the same piece placement after ten plies. Chaotic starts exclude the four-ply prefixes of earlier books and the named lines.

We removed 288 candidate starting placements that appeared in a conservative scan of 62.5M training rows. We also excluded the original books, held-out puzzle paths, endgame starts and the ordinary development boards. These placement checks include file reflection and color reversal. All 384 selected starts were checked again and all 768 evaluation scores reproduced. Shared early moves, later transpositions and exposure during external teacher training remain possible.

Report the point score with draws worth half a point. Average over colors and seeds within each opening. Then draw whole groups of lines that reach the same placement after four plies, with replacement. Divide total points by total games in each draw. The middle 95% of 20,000 draws gives the interval for these fitted players. Keep each suite separate. The same starts recur across sizes.

## Run locally

Supply the pinned `a.tsv` through `e.tsv` files from the Lichess source above. Use the recorded Stockfish binary and the existing V27, V44 and Rev 2 data on the local disk. Run from the checkout. The [builder](../../benchmarks/data/rev2_suites.py) verifies hashes and resumes complete blocks.

```sh
python -m benchmarks.data.rev2_suites --work "$WORK" --source "$WORK/v61/sources/lichess" \
  --engine "$WORK/v18/teacher/stockfish/stockfish-macos-universal" --out "$WORK/v61/suites"
```

Use the [match runner](../../benchmarks/evaluation/rev2_matches.py) for any pair of checkpoints. Store each matchup separately. Keep each JSON record beside its weights.

```sh
for suite in realistic balanced chaotic
do
  python -m benchmarks.evaluation.rev2_matches --candidate "$PLAYER" --opponent "$REFERENCE" \
    --openings "$WORK/v61/suites/$suite.json" --out "$RUN/$suite"
  python -m benchmarks.evaluation.rev2_matches --aggregate "$RUN/$suite" --group-plies 4 \
    --openings "$WORK/v61/suites/$suite.json" --out "$RUN/$suite-grouped"
done
```

Pass multiple matched runs for a single suite to `--aggregate` to pool seeds. Read `grouped.paired_bootstrap_95pct` for the interval accounting for shared early moves. The regular interval treats all final starting placements as separate.

[Local trial design](../training/rev2.md) · [Data checks](quality.md)
