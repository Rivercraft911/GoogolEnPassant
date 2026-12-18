# What changed after teaching the queen ending?

Book became better at playing mate in one. The smaller Blunder mostly traded stalemates for repetitions. Both models used the same [4,096-visit trial](../training/finish-replay.md), including 512 targeted positions and 3,584 ordinary replay positions. Blunder has 469,142 weights and Book has 982,214. Each pair of shuffles started from one released checkpoint, and every player chose the greedy legal move in one forward call.

## Can the policy convert the whole win?

Each run played 64 winning and 64 drawn starts before promotion against the same seeded tablebase defender. All players saved all 64 draws. Counts below average the two shuffles. Fractional counts summarize differences across shuffles.

| Player | Frozen parent | Ordinary replay | Shuffled labels | Exact finish labels | Finish minus ordinary, points per 100 starts (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blunder | 36 | 36 | 36.5 | 36 | 0.0 (−11.7 to +10.9) |
| Book | 38 | 39.5 | 41.5 | 43.5 | +6.3 (−3.9 to +16.4) |

Against shuffled training, Book gained two conversions on average (+3.1 pp, −5.5 to +11.7). Blunder lost half a conversion (−0.8 pp, −11.7 to +9.4). On Blunder's winning starts, ordinary replay ended in 21 stalemates and three repetitions on average. Exact training ended in 13 stalemates and 11.5 repetitions. Shuffled training also ended in 13 stalemates, with 10.5 repetitions. For Book, exact training reduced stalemates from 12.5 to nine versus ordinary replay, while both produced 11 repetitions. These counts describe complete games, including moves before promotion.

## Which moves transferred?

Take all post-promotion decisions on the won starts from both frozen parents’ recorded games. Use each placement family once, remove all training families and score every checkpoint on the same positions. The resulting development panel includes 59 mate-in-one decisions from 46 starts and 74 decisions from 41 starts with a stalemate available, a winning alternative and no mate in one. The exact labels here assume fresh clocks. The game referee keeps the full history.

| Correct greedy decisions | Frozen parent | Ordinary | Shuffled | Exact |
| --- | ---: | ---: | ---: | ---: |
| Blunder, immediate mate / 59 | 56 | 56 | 51.5 | 54 |
| Blunder, keeps win / 74 | 50 | 51.5 | 59.5 | 59 |
| Book, immediate mate / 59 | 43 | 45 | 45 | 54.5 |
| Book, keeps win / 74 | 59 | 61.5 | 64 | 66 |

Book’s clearest transfer was recognizing immediate mate. Its advantage on quieter winning moves shrank from 4.5 choices against ordinary replay to two against shuffled labels. Blunder put more probability on mating moves (51.0% versus 36.0% for ordinary), yet it ranked a mating move first on two fewer boards. Neither higher target probability nor fewer stalemates established stronger unrestricted play. These selected boards can share trajectories. The comparison does not estimate the frequency of either decision in ordinary games.

## Ordinary play

Each cell compares exact finish training with the named control in unrestricted games. The two shuffles played both colors on 96 unsealed screen openings. Intervals resample the 49 distinct four-ply opening families after pairing colors and shuffles. Each cell represents 384 games.

| Player | vs ordinary replay | vs shuffled | vs frozen parent |
| --- | ---: | ---: | ---: |
| Blunder | 50.0% (46.8–52.7) | 49.6% (46.1–52.8) | 50.8% (46.9–54.3) |
| Book | 49.0% (46.7–51.3) | 50.4% (48.0–52.9) | 49.9% (46.3–54.4) |

All 2,304 games finished. None of the six comparisons established a playing-strength gain. [Counts and paired measurements](../../benchmarks/results/v63-finish.json)

## Next experiment

Test whether the player can make measurable progress toward mate when many moves keep the theoretical win. In KQvK, retrograde analysis can rank every winning move by the number of plies required under the longest defense. On the same training boards, compare the shortest-mate moves with all WDL-preserving moves and with an equally sparse random subset of those winning moves. Retain matched ordinary replay and test whole games before promotion. See the [locked design](../training/queen-distance.md).

The SSD files under `work/v63/finish` contain the training records, full game lines and per-move audit. To regenerate the decision audit from the repo, run `PYTHONPATH=src:. ../work/.venv/bin/python -B -m benchmarks.reporting.finish_transfer --work ../work --out ../work/v63/finish/decision-audit.json`. For the unrestricted matches, run the existing `benchmarks.evaluation.rev2_matches` with `../work/v63/openings/screen.json` against each seed-matched ordinary and shuffled checkpoint and each frozen release. Aggregate the two shuffles with `--group-plies 4`.
