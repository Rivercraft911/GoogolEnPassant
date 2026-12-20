# Do the head-count gains carry over to familiar openings?

On [320 policy openings](../results/v64-attention.md) the 10M
twelve-head player gained 4.30 points against L1-long and 5.16 against
Pawn relative to ordinary 10M Book. Its direct score of 52.58% missed the
55% target. Can we see similar gains from named openings? We chose this
diagnostic after the 10M results and before seeing the games for the
[12M comparison](v64-budget.md).

Use the same three seed-6411 players from the cost comparison. Ordinary
Book has six heads and 982,214 weights, trained on 10M or 12M positions.
The twelve-head player has 997,958 weights and trained on 10M. All
use two passes, one greedy network call per move and the 80/20 blend.

The main question is how twelve heads score against six at 10M on the
**128 named theory lines**. Also compare twelve heads to six at 12M,
and 12M to 10M with six heads. Report each player's results against
L1-long and Pawn. Repeat separately for the balanced named lines and
the chaotic starts. Use the [same suites and procedures](v64-openings.md)
as the main study. Do not combine scores across suites. No four-ply
family in these sets appears among the 320 policy openings. All three
sets have been used for development.

Keep both colors, a 320-ply cap after the opening, half points for
draws and both bounds on incomplete games. Each matchup has 256 games.
Use paired intervals from 20,000 draws of the four-ply families, keeping
all associated lines and colors together. Replay the existing 1,536
games between ordinary 10M Book and the two fixed opponents. Run the
other 5,376 games on CPU. Report all comparisons regardless of the
results. The estimates share a training seed, so these extra games
cannot provide independent confirmation for promotion.

## Reproduce

Use the [local setup](v64-local.md#local-reproduction) and the completed
attention, budget and 60M opening reports. The
[evaluation](../../benchmarks/reporting/v64_head_openings.py) verifies
both the training exclusions and all reused game records. A file named
`STOP` under `$W/v64/budget/6411/suites` pauses the next block.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_head_openings --work "$W"
V64_HEAD_OPENINGS_WORK="$W" nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_head_openings
```
