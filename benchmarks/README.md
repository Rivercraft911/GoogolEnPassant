# Did the students get better?

**Keep the scaled ordinary player as the default.** The strongest evidence comes from the halfway checkpoints. Every player improved its engine agreement over the second half of the pass. The three runs share both a starting point and a dataset, so treat the differences as a check on sensitivity to training order.

Peer learning closed 38% of the gap to the other two players’ distributions. On the fresh test it corrected 742 misses per seed on average and introduced 761 new ones. The full distribution became slightly closer to the engine, even as the most likely move matched it a little less often. Directly averaging the two teachers performed better on average than fitting a small correction to mimic them.

The tactical module found more mates and solved more puzzles for every seed. It failed the calibration requirement on overall cross-entropy for all three. We report the preset fallback threshold of 3 for diagnosis only. A second read helped this module find more immediate mates while worsening its overall cross-entropy. There is no clear general improvement from repeating the computation.

## Results across three seeds

All v4 entries average the same three seeds. Test counts are per 32,768 boards. There were 125 opportunities to deliver mate and 1,715 positions where a move could allow or avoid immediate mate. Only the puzzle column uses the separate public set.

| Player | Engine hits ↑ | Cross-entropy ↓ | Mates found ↑ | Mates allowed ↓ | Full puzzles ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| v3 base | 36.88% | 2.1910 | 42.0 | 308.0 | 28.20% |
| v3 guard | 37.00% | 2.1895 | 42.0 | 218.0 | 28.45% |
| v4 halfway | 39.83% | 2.0683 | 61.7 | 250.7 | — |
| v4 base | 42.74% | 1.9556 | 73.7 | 213.3 | 44.94% |
| With peer learning | 42.68% | 1.9530 | 71.3 | 217.3 | 45.09% |
| With tactical module | 42.78% | 1.9704 | 97.7 | 204.3 | 47.97% |
| Peer, one read | 42.70% | 1.9537 | 72.0 | 217.3 | — |
| Tactical, one read | 42.78% | 1.9620 | 92.3 | 210.0 | — |
| Two teachers averaged | 43.02% | 1.9465 | 71.3 | 215.7 | — |
| All three averaged | 43.10% | 1.9435 | 73.0 | 220.0 | — |

The earlier local reference runs solved 7,464 full lines with [Pawn](https://github.com/d3xvn/pawn) and 7,752 with [David](https://github.com/Xtardy/tinypawn) under the same greedy scoring procedure.

## What changed for each student?

Fixes and losses compare with that seed’s ordinary player on the same test boards. Each counts a change in whether the selected move matched a maximum engine score. A different move can leave the hit unchanged.

| Seed | Player | Hits | Changed | Fixes | Losses | Mates found | Allowed | Full puzzles |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 401 | base | 14,014 | — | — | — | 74 | 211 | 4,472 |
| 401 | peer | 13,951 | 3,038 | 732 | 795 | 69 | 213 | 4,510 |
| 401 | shared | 14,023 | 144 | 41 | 32 | 98 | 202 | 4,778 |
| 503 | base | 13,980 | — | — | — | 75 | 217 | 4,576 |
| 503 | peer | 14,007 | 3,099 | 766 | 739 | 72 | 219 | 4,465 |
| 503 | shared | 13,985 | 103 | 29 | 24 | 94 | 210 | 4,832 |
| 607 | base | 14,024 | — | — | — | 72 | 212 | 4,433 |
| 607 | peer | 14,003 | 2,906 | 728 | 749 | 73 | 220 | 4,552 |
| 607 | shared | 14,047 | 102 | 42 | 19 | 101 | 201 | 4,782 |

## Imitation check

On the 262,144 training boards, the two teachers disagreed on their first choice 16.38% of the time on average. On separate calibration inputs, divergence from those two teachers went from 0.02755 to 0.01705 nats. The students matched the two teachers’ combined first choice 85.53% of the time before training and 88.53% afterward.

[Per-player scores](results.csv) · [Imitation measurements](imitation.json) · [Hashes, seeds and threshold trials](run.json)

## Protocol

- Continue the same v3 base on the same dataset with seeds 401, 503 and 607. Retain all three. Use 401 as the example package regardless of results.
- Compare the ordinary model, a peer student and a shared tactical module. A separate diagnosis removes the second read at inference. The networks were trained for two reads.
- On 32,768 calibration boards, try tactical thresholds of 0, 1, 2, 2.5, 3, 3.5, 4, 5 and 6. Require at least the base player’s teacher hits, no increase in policy cross-entropy and at most 1.5% changed choices. Maximize immediate mates found minus avoidable mates allowed. Break ties in favor of the higher threshold. Report a failed calibration at threshold 3 for diagnosis only.
- Evaluate frozen choices on 32,768 distinct test boards. A third pool remains for later work. Never use test scores to change thresholds.
- Compare each student with the mean distribution of its two teachers and with the three-way mean. These references require multiple networks. They exceed the one-million-parameter budget.

## Reading the numbers

An **engine hit** means the chosen move has the highest stored mover score, including ties. Unscored moves count as misses. The stored search covers up to five candidates. A miss can still be a good chess move. Cross-entropy in nats measures the full distribution against that same teacher and is better when lower.

An **avoidable error** gives the opponent mate in one when at least one safe move existed. A **mate found** ends the game immediately. We compute both with the chess rules on all legal moves, separately from engine labels.

For the [public ChessBench puzzles](https://storage.googleapis.com/searchless_chess/data/puzzles.csv), pick the highest-scoring legal move without search. Continue along the supplied replies. An alternative immediate mate also passes at the end of the line. One missed solver move fails that puzzle. The 10,000 puzzles contain 23,251 solver decisions. This is a repeated benchmark, separate from the fresh board test. No rating follows from these counts.

## Repeat the comparison

After [training](../docs/training.md#run-it), run the command below in the checkout. For new research, substitute untouched evaluation data. The previous v3 guard is a historical reference available only in the original experiment.

```sh
python benchmarks/compare.py "$R" "$D/evaldata/test.npz" "$R/test_masks.npz" \
  --start "$D/v3.safetensors" --puzzles "$D/puzzles.csv" --out "$R/comparison.json"
```

[Training](../docs/training.md) · [Data](../docs/data.md) · [Architecture](../docs/architecture.md)

### Are the students actually imitating?

On calibration boards, compare each student and its frozen starting player with the mean distribution of the other two frozen players. Forward KL divergence measures the gap between distributions in nats. Lower is closer. Top-choice agreement simply counts matching picks. Neither metric says who plays better. This diagnostic reads board inputs only.

```sh
python benchmarks/imitation.py "$R" "$D/evaldata/calibration.npz" --out "$R/imitation.json"
```
