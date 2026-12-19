# Measuring how Book and Blunder scale

[Results and forecasts](../results/rev2-laws.md) · [Original scaling plan](rev2-scaling.md) · [Game protocol](rev2-play.md)

## How the estimates work

Use one completed schedule per seed and budget. Count positions once per fit. A distinct position here means a fresh archive row. Multiple rows can refer to related games or the same placement. The fits used 500K-row blocks, batch size 512, 256 warmup steps, Muon with AdamW, BF16 and two-pass Echo. The policy mixed L1-long and archive probabilities in an 80/20 ratio. The archive supplied the value target. Seeds, shuffles and hardware vary across budgets.

| Budget | Book seeds | Blunder seeds |
| --- | --- | --- |
| 1M | 6231 | 6111, 6112, 6231 |
| 5M | None | 6131, 6341, 6342, 6351, 6352 |
| 10M | 6221–6223, 6371–6372 | 6211–6213, 6361–6362 |

These are [finished MLX runs](../../benchmarks/reporting/rev2_endpoints.py) with the same ordered source blocks. We excluded replay, altered targets, modified networks, experimental Torch fits and snapshots from longer schedules. For example, [Book at 1M](../results/rev2-size.md#can-more-positions-compensate-for-a-smaller-model) scored 30.47% against Pawn after completing its own schedule. The 1M checkpoints from 10M schedules averaged 23.00%.

On each board let q be the blended legal policy and p the model policy. We measure KL(q‖p) in nats by subtracting the entropy of q from cross-entropy. We average over 8,192 V59 development boards, then across seeds at equal weight. The [audit](../../benchmarks/reporting/rev2_scale_overlap.py) compares piece placements against the training selection in four orientations. It ignores castling rights, history and en passant. Rerun it if the selection changes.

The [game study](../../benchmarks/reporting/rev2_endpoint_games.py) reused 16 pairings and added 22, each with 192 games. It verified all records against the same 96 development opening histories. Every player chose the first maximum among legal moves with a single network call. The cap was 320 half-moves after the opening. To estimate score changes, average both colors and every seed at each budget on each opening. Subtract on the same starts, then resample the 50 four-ply families together 20,000 times. These intervals condition on the available fits. Training seeds differ across budgets.

### Loss and game score

For a fixed model and recipe, let K be mean KL and D be millions of fresh positions. We use a power law with an assumed floor F. For each choice of F the two measured budgets fix the exponent.

```text
K(D) = F + (K₂ − F) (D/D₂)^(-α)
α    = ln((K₁ − F)/(K₂ − F)) / ln(D₂/D₁)
F    = f K₂,  f in {0, 0.5, 0.75}
```

We use D₁ = 1 and D₂ = 10 for both sizes. Each doubling removes 1 − 2^(-α) of the error *above the assumed floor*. We also fit a free floor to Blunder's three means and repeat for all individual seed combinations as a diagnostic. A negative floor would be incompatible with KL, so we report when no nonnegative solution exists.

We fit the log odds of expected points against each rival as a line in K. A second model extends a constant log odds gain per doubling. For score s define logit(s) = ln(s/(1 − s)). A draw contributes half a point.

```text
logit(s(D)) = logit(s₁) + t × (logit(s₂) − logit(s₁))
Loss-based t = (K₁ − K(D)) / (K₁ − K₂)
Steady-gain t = ln(D/D₁) / ln(D₂/D₁)
```

For the retrospective Blunder check, D₂ = 5. All floors and slopes use only 1M and 5M. The published 10M score provides the comparison. We saw the broader research results before constructing these scenarios. Use the [saved predictions](../../benchmarks/results/v63-laws.json) unchanged to check the next completed fits. Score each projection by absolute error in nats and absolute percentage-point error against each opponent. Report both rivals even if they disagree. Adding a fresh opening suite requires measuring the old weights there too.

## Measure more budgets in one run

This is a proposal. No training or rental is scheduled. The [optimizer](../../src/gep/training/scale_core.py) holds its learning rate steady after warmup, then decreases it over the final quarter. The [schedule test](../../tests/training/test_rev2_scaling_prefix.py) checked both optimizers at every step before each split. That makes it possible to finish short schedules from copies of a longer run.

| Finished budget | Copy full state after | Extra training to finish | Final update count |
| --- | ---: | ---: | ---: |
| 10M | 7.5M | 2.5M | 19,540 |
| 30M | 22.5M | 7.5M | 58,620 |
| 60M | 45M | 15M | 117,240 |
| 180M | Original trajectory | — | 351,720 |

Start with a common order and seed. Save weights, optimizer moments, update counters, data cursor, precision and random state. Finish each copy on the next fresh blocks with its own decay. Resume the original trajectory at its saved split if continuing. The snapshots used for inference alone cannot restore optimization. A pilot must check resumed updates, the new decay horizon and identical data order before using the savings in a paid run.

We can pause after the 60M result with 70M visits of work and 60M labeled rows. Finishing all four budgets uses 205M visits on 180M labeled rows, compared with 280M visits for separate runs. All four share a prefix and count as one training seed. Repeat a decision-changing result with another seed. Keep [held-out games and tactical and endgame checks](rev2-scaling.md#proposed-decision-order) separate from curve fitting.

## Research that informs the next test

- [Hägele et al., NeurIPS 2024](https://arxiv.org/abs/2405.18392) studied a constant learning rate followed by short decay phases in language models. Their approach motivates the shared training plan. Our 25% decay follows the existing chess optimizer.
- [Ruoss et al., NeurIPS 2024, Tables 1 and 2](https://arxiv.org/pdf/2402.04494#page=6) reported strong search-free chess at 270M parameters. Their 9M ablations favored predicting the values of candidate moves. That comparison also used many more labeled actions. Test a training-only loss for move values on the same boards and compute budget. Keep the top move from one forward call at play time.
- [Miłosz et al., Table 1](https://arxiv.org/pdf/2608.27757#page=11) compared search-free self-play updates to a frozen Chessformer. One variant scored 54.5% against the base over 1,000 games. Another improved puzzle accuracy by 1.05 points and scored 49.25% in play. Their best ladder gain was about 17 points in their own rating pool. Their model, opponent pool and training budget differ from ours.
- [Scaling Laws for a Multi-Agent Reinforcement Learning Model](https://arxiv.org/abs/2210.00849) measured AlphaZero on Connect Four and Pentago. The work motivates fitting playing strength separately from supervised loss. We estimate our own trends against fixed chess opponents.
- The [L1-long experiment log](https://github.com/KilroyHere/chess-nn/blob/main/experiments/goal150/LEDGER.md) provides a close size comparison. Its three-pass and five-pass fits on the same data differed by four rating points with wide overlapping intervals. This supports tracking new rows and repeated visits separately.

The [planned self-play pilot](rev2-selfplay.md#proposed-first-learning-experiment) uses full games, the frozen parent's value estimate and a shuffled-outcome control. Compare against the parent, a held-out opponent and L1-long. Track outcomes, tactics and endgames after changing objectives. Refit a separate curve against fresh self-play games and compute. An RL update could improve play while increasing divergence from the supervised mixture.

## Reproduce

The curve calculation uses only Python and the three checked-in input reports. From the repository root, compare the generated report to the saved one.

```sh
python3 -B -m benchmarks.reporting.rev2_laws | diff - benchmarks/results/v63-laws.json
```

The optional local reproduction requires the [original SSD environment](rev2-confirmation.md#preview-the-decision), trained checkpoints and previous match receipts. It performs CPU evaluation only. It will play missing games for the new pairings. The overlap audit reads the source archives. Set OUT to a new directory on the external drive.

```sh
export PYTHONPATH="$PWD/src:$PWD"
W="$PWD/../work"
P="$W/.venv/bin/python"
OUT="$W/v63/size/check-laws"
mkdir -p "$OUT"
"$P" -B -m benchmarks.reporting.rev2_endpoints --work "$W" --out "$OUT/v63-endpoint-loss.json"
"$P" -B -m benchmarks.reporting.rev2_endpoints --work "$W" --panel v59 --out "$OUT/v63-endpoint-v59.json"
"$P" -B -m benchmarks.reporting.rev2_scale_overlap --work "$W" --out "$OUT/v63-endpoint-overlap.json"
"$P" -B -m benchmarks.reporting.rev2_endpoint_games --work "$W" --workers 2 --out "$OUT/v63-endpoint-games.json"
cp benchmarks/results/v63-scale-pool.json "$OUT/"
"$P" -B -m benchmarks.reporting.rev2_laws --results "$OUT" | diff - benchmarks/results/v63-laws.json
```
