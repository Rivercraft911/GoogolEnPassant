# How we judge a training run

A good policy should improve across ordinary positions and puzzles. We also track which moves it spoils. A model that always gives check can look impressive on a few tactical examples.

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
