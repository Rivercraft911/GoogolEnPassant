# How do the newer checkpoints play against V1?

**Holy Hell scored 72.03% against the original Holy Hell after 1M positions each.** Book also improved over its release. The Blunder result is close enough to be inconclusive. These matches help choose which trained players to try.

| Model | Parameters | Rev 2 positions | V1 positions | Rev 2 wins / draws / losses | Rev 2 score | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blunder | 469,142 | 10M | 61M | 166 / 325 / 149 | 51.33% | 48.59–54.14% |
| Book | 982,214 | 60M | 30M | 222 / 329 / 89 | 60.39% | 57.81–62.89% |
| Holy Hell | 9,882,134 | 1M | 1M | 317 / 288 / 35 | 72.03% | 69.69–74.38% |

Each pair played both colors from each of the [320 policy openings](v64-suites.md#check-on-more-starts).
All 1,920 games finished. A draw earns half a point. Intervals use
20,000 bootstrap samples of the 320 four-ply opening families. Each family
keeps both colors together. The intervals describe these checkpoints on
this opening distribution. They exclude variation between training seeds.

## What changed

Both sides use Echo, with four shared blocks visited twice and one network
call per move. The [original releases](v27-scale.md) used seed 2701.
The newer players learned an 80% L1-long and 20% archive move distribution
with archive values. Blunder and Book used seed 6411. Holy Hell used seed
6231. The training sets and seeds changed for every pair. Blunder used
about one sixth as many visits as its release and Book used twice as many.

For a test of the recipe with equal starting weights and identical training
boards, see [the three-seed comparison](rev2-confirmation.md) and the
[1M Holy Hell comparison](rev2-size.md#does-the-training-recipe-transfer-to-holy-hell).
For different model sizes trained on the same million positions, see
[the size study](rev2-size.md#three-sizes-after-a-full-1m-schedule).

## Reproduce

The [score file](../../benchmarks/results/v64-releases.json) identifies both
weights and both metadata records for each pairing. These are development
games. The reserved tests remain sealed.

Use the project environment on Apple silicon. Set `W` to the local work
directory, `REV2` to the candidate weights, `V1` to the corresponding
release weights and `OUT` to a separate directory per family. The
[match runner](../../benchmarks/evaluation/rev2_matches.py) uses one CPU
player per side, the highest legal score, queen promotions and immediate
draw claims. The limit is 320 half-moves after each 14-ply opening.

```sh
python -m benchmarks.evaluation.rev2_matches \
  --candidate "$REV2" --opponent "$V1" --cap 320 \
  --openings "$W/v63/extra/book.json" --out "$OUT/matches"
python -m benchmarks.evaluation.rev2_matches \
  --aggregate "$OUT/matches" --group-plies 4 \
  --openings "$W/v63/extra/book.json" --out "$OUT/replay"
```

The second command replays the saved lines and checks the game records.
Check the win, draw and loss counts and the `grouped.paired_bootstrap_95pct`
interval in `$OUT/replay/summary.json`.
