# Check the scale comparison on named openings

The [first 96 starts](../results/v64-suites.md) include 17 realistic families and five balanced families. The additional 320 policy openings have much broader coverage, but they tend to be unusual. It is still unclear whether extra training improves play in familiar positions.

## Which games to play

Reuse the [published V61 suites](../datasets/opening-suites.md) previously used in the [V63 comparison](../results/rev2-confirmation.md). The new players have already played 96 and 320 development starts at 10M and 30M. We selected these three further tests after observing those results, before any of these games and before completing 60M. Leave the V63 scale suites and all V64 reserved material sealed.

| Suite | Starts | Four-ply families | Families shared with the 96 starts | Maximum absolute centipawns |
| --- | ---: | ---: | ---: | ---: |
| Named theory | 128 | 63 | 18 | 125 |
| Balanced named lines | 128 | 48 | 12 | 25 |
| Chaotic | 128 | 128 | 0 | 150 |

Each position met its bound at 16,384 and 131,072 Stockfish nodes. The training selection excludes all three sets of roots and protected branches. No starting placement repeats from either earlier development test. No four-ply family overlaps the 320 policy starts. The two named sets share some families with the 96 starts, so keep all results separate. A choice of lines spread over opening codes does not estimate frequency in human play.

## Measures

Keep seed 6411 and the ordinary 982,214-weight Book with two traversals and one greedy call. Compare the 10M and 30M players, then add 60M, using both colors of every opening. Play each checkpoint against L1-long and Pawn and every larger budget against each smaller budget. Use the [same result rules](v64-evaluation.md), 320-ply cap, half points for draws and low and high scores for incomplete games.

The main check is the paired change in score against L1-long on the 128 theory starts from 10M to 30M and from 30M to 60M. Also show the balanced and chaotic results, direct matches and Pawn scores. Keep the 95% intervals by four-ply family and the same bootstrap draws as the original comparison. Report all groups even if they disagree. Do not feed these matches back into the scaling forecasts. All 6,912 games across the three budgets together measure a single training trajectory.

## Reproduce

After the main comparison at each budget, run the [CPU matches](../../benchmarks/reporting/v64_openings.py) from the [local environment](v64-local.md#local-reproduction). Stop with a file named `STOP` in `$W/v64/opening-eval`. Existing blocks are replayed before results are accepted.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_openings --work "$W" --through 30
V64_OPEN_WORK="$W" V64_OPEN_THROUGH=30 nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_openings
```

At 60M use 60 in both commands. The later report repeats the scores against the fixed rivals. It retains the earlier direct contest in the 30M report and adds the two new direct matches. Count all repeated games once.
