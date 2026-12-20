# What did Book learn from each target?

The move chosen most often can hide changes in confidence. When the 80/20 policy and L1-long favor different moves, [Book picked the policy favorite less often at 30M than at 10M](../results/v64-quality.md). A better fit to the full distribution can still have that effect. Check which probabilities changed before deciding what more data could buy.

We designed this analysis after seeing the 30M games, move grades and top choices. The 60M training run was labeling new positions. Neither policy-emphasis player had started. Keep the ordinary two-pass Book, 982,214 parameters and seed 6411. Use the existing V59 boards with CPU inference in batches of 128. All results are exploratory.

## Loss by source

Let `q = 0.8 t + 0.2 a` be the target on a board. Here `t` is the L1-long policy and `a` the archive distribution used by the trainer. For a change from student `p` to student `r`, positive gain denotes falling error.

```text
gain(q) = KL(q || p) − KL(q || r)
        = 0.8 gain(t) + 0.2 gain(a)
```

This follows from linearity of cross-entropy in the target. Entropy cancels within each difference. The same identity does not hold for the absolute KL values. Check the identity per board to within 0.00001 nats to allow for the stored floating-point targets. Require the overall KL and greedy move choices to match the main measurements. A decomposition of prediction error cannot identify which training source caused a change.

## Move probabilities

Keep all 8,192 boards for the total loss and split them by whether the top moves of `q` and `t` agree. On the 1,663 disagreements report the probability on each of these two choices and all other moves combined. The primary measure here is the student's probability on the blended favorite minus its probability on the teacher favorite. Also report the mean absolute deviation from the target gap. A higher gap can favor the blended choice even at the cost of overconfidence.

Repeat on the 343 disagreements where the archive move beat the L1-long move by at least 0.10 expected points at the smaller offline search budget. Preserve all flags, including reversals. Treat this as a nested diagnostic. Stockfish helped generate the archive, so that subset is particularly favorable to archive moves.

Report 2M, 4M, 8M, 10M, 30M and 60M. Pair changes from 2M to 10M, 10M to 30M, then 30M to 60M. Compare [Focus and Uniform](v64-focus.md) to 10M and each other when available. Evaluate every model relative to the original target. Use 4,096 paired resamples by board for 95% intervals. All checkpoints share a trajectory, and none of these measures replace games.

## Reproduce

After the [move grades](v64-quality.md) have been verified, use the [CPU analysis](../../benchmarks/reporting/v64_probability.py) with the [local environment](v64-local.md#local-reproduction). It uses only existing grades.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_probability --work "$W" --through 30
V64_PROB_WORK="$W" V64_PROB_TAG=30m nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_probability
```

Use `--through 60` and tag `60m` after the last scale measurement. Adding `--emphasis` to that command reads the two trained alternatives and requires their completed coverage of the same boards. Its tag is `focus`.
