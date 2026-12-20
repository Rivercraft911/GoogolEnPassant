# Does replay protect bishop endings?

The [queen study](../results/v64-queen.md) taught Book to choose moves that
its frozen policy could finish. Queen wins improved, but conversion from
bishop-and-pawn starts fell by 4.69 points. Most failures came after promotion.
This exploratory follow-up tests whether the material present in a small
replay sample changes what Book retains.

## Comparison fixed before collecting games

Keep both 10M Book parents (6221 and 6222), their two sets of 512 original
queen lessons and their exact order. Each student has 982,214 parameters,
two passes and one greedy network call per decision. Use the same two
4,096-position CPU updates, including batches of 32, learning rate 0.00003
and the penalty for moving away from the previous policy.

| Player | Queen lessons per batch | Ordinary examples | Successful moves from the original parent |
| --- | ---: | ---: | --- |
| Parent | 0 | 0 | None |
| Original update | 4 | 28 | None |
| Queen replay | 4 | 26 | Two with queen alone |
| Bishop replay | 4 | 26 | Two with queen and bishop |

Both replay arms replace slots one and seventeen in each batch, originally
ordinary examples. Use one decision per won game after promotion, shuffled
within the game, with the intended material still on the board. Teach only
the original move. Each parent plays from the same 1,024 winning pawn
starts per material type. Keep the first 512 eligible demonstrations per
type and parent, without repeating a placement family. Stop if any supply
falls short. The second round reuses the original queen targets mined from
the original first update. This isolates the replay change.

## New development cases

Draw from the [original generator and protections](v64-queen.md). Exclude
all earlier pawn roots, the parents' pretraining placements, earlier queen
lessons and prior queen test families. Select the new tests before any
demonstrations, preventing test roots from entering the lesson pool.
Use seed 640711 for sampling, 640712 for demonstration defense and 640713
for evaluation defense. A fixed Syzygy opponent keeps the best outcome with
reproducible tie breaks. Play up to 240 plies with all draw claims. Cases
can converge after the start. Count visits to replayed placements.

* Solve all legal queen positions under each final policy. Measure mate
  against every defense on 2,048 fresh queen starts.
* Play 1,024 won and 256 drawn pawn starts each with and without a bishop.
  Evaluate the exact same cases and colors for every player.
* Pair outcomes within each parent and start, average over the two parents
  and resample whole starts 20,000 times. Report 95% intervals and individual
  changes for each parent. These intervals describe variation across starts.

The primary comparison is bishop replay against the original update on
winning bishop-and-pawn starts. Seek at least two points of improvement,
positive for both parents with a paired lower bound above zero. Require a
positive lower bound against queen replay to credit the bishop examples.
To retain the skill, also require lower bounds above minus two points for
queen guarantees against the original update and for both pawn conversions
and both draw rates against the unmodified parent. Show each comparison
even if an earlier requirement fails.

Use the [local SSD environment](v64-local.md#local-reproduction) and the
completed queen study. This diagnostic cannot qualify a general player for
promotion. Keep the larger training decision and reserved games separate.

## Reproduce locally

The [collector](../../benchmarks/data/v64_retention.py) generates the
development panels and plays 4,096 demonstration games. The
[trainer](../../benchmarks/training/v64_retention.py) uses the original
objective and solver for both updates and solves the four final policies.
The [evaluation](../../benchmarks/reporting/v64_retention.py) verifies the
eight final policies, rechecks the reachability tables and plays 20,480
games. The last command replays all stored games without generating new
ones and compares the full report.

```sh
nice -n 13 "$P" -Bu -m benchmarks.data.v64_retention --work "$W" --execute
nice -n 13 "$P" -Bu -m benchmarks.training.v64_retention --work "$W" --execute
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_retention --work "$W" --execute
V64_RETENTION_WORK="$W" nice -n 13 "$P" -B -m unittest tests.data.test_v64_retention \
  tests.training.test_v64_retention tests.reporting.test_v64_retention
```

Use `$W/v64/retention` for the new games, manifests and summary. The two
additional model names are `retainB` and `retainQ` in the original study's
`runs` and `solves` directories. Creating `$W/v64/queen/STOP` stops the
study at its next check. Remove the file before resuming.

## Further checks after the conversion results

The bishop-specific hypothesis failed. The queen-only control had the
highest average on all three winning tests. The following comparisons are
exploratory and leave the original decision intact.

* Count the starts where no player could encounter a trained placement.
  On queen roots exclude any possible defensive route to a queen lesson or
  replayed queen family under any of the eight policies. On winning pawn
  starts exclude any root where a recorded game reached one of that seed's
  queen lessons or replayed placements on the attacking turn. Use the
  same remaining roots for both seeds and every player. These subsets
  depend on the fitted policies and may be easier than the full sets.
* Use the [original queen screen](v64-queen.md) of 96 development openings
  to test both replay arms against the parent and original update, then
  against each other. Each comparison has 384 games over both seeds and
  colors. Pair the two seeds and colors within each four-ply opening family.
  Show all five results with 95% intervals. These games assess transfer to
  ordinary play. They cannot promote a model.

Run the [exposure analysis and games](../../benchmarks/reporting/v64_retention_extra.py)
against the completed, verified conversion report.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_retention_extra --work "$W" --execute
V64_RETENTION_EXTRA_WORK="$W" nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_retention_extra
```
