# Measure the effect of repeated passes on more openings

At 10M, the [twelve-head comparison](../results/v64-attention.md) used
320 additional four-ply families to detect modest changes. The original
[depth](v64-depth.md) and [growth](v64-growth.md) plans use 96 starts in
50 families. We want a comparison of all four alternatives on the same
openings as the head count study. Adding this check after the depth
fits and before their match results leaves the original tests in place.

Use the same seed-6411 models and the [320 development openings](../results/v64-suites.md)
from the main series. They are separate from the original 50 families.
All models have 982,214 weights. The control is ordinary 10M Book with
eight block applications in one forward pass. Keep both colors, greedy
play, a cap of 320 plies after each opening and half points for draws.

| Study | Main contrast | Other direct comparisons |
| --- | --- | --- |
| Depth | Three passes throughout vs two throughout | Three passes late vs control, full vs late |
| Growth | One pass early vs two throughout at 10M | One pass early at 11.5M vs control, 11.5M vs 10M with the same early phase |

Play all four alternatives against L1-long and Pawn and compare the
changes in score to ordinary Book's on paired openings. Each study
rechecks the same 1,280 ordinary rival games and adds 4,480 new games.
Report the two studies separately using all matches, regardless of the
first 96 openings. Use 20,000 paired resamples at the four-ply family
level. Count unfinished games at both extremes.

These starts have been used in prior development decisions. The
measurements can reveal sensitivity to the opening set. They leave
training-seed variation unresolved. Apply the original
[decision criteria](v64-local.md#decision). Keep reserved games sealed.

## Reproduce

Use the [SSD environment](v64-local.md#local-reproduction) after the
corresponding 96-start reports. The [evaluator](../../benchmarks/reporting/v64_pass_games.py)
checks the original players, manifests and opening exclusions. Use a
`STOP` file in `$W/v64/pass-games/$study` to pause the evaluation.

```sh
for study in depth growth
do
  nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_pass_games --work "$W" --study "$study"
  V64_PASS_WORK="$W" V64_PASS_STUDY="$study" nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_pass_games
done
```
