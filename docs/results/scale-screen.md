# How much depth does Echo need?

**Keep three size targets.** Test one pass and a switch to two passes at 469K, nine independent blocks at 986K, and a wider player near 10M. These sizes count parameters. Every new model in the first comparison saw **65,536 training positions**. Our older 10M-position Echo still has 469,142 parameters.

## Short training runs

One pass won the early engine check in each of three paired comparisons with standard Echo. Switching from one to two passes halfway through also improved on standard Echo. Both changes retain the two reads in the move scorer. Only the number of trips through the four board blocks changes.

| Board encoder | Parameters | Seeds | Archive hits / 8,192 | Engine points / 100 | Boards/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| One pass | 469,142 | 3 | 2,665.7 | 44.59 | 5,675 |
| One pass then two | 469,142 | 3 | 2,646.3 | 44.07 | 4,224 |
| Standard Echo, two passes | 469,142 | 3 | 2,564.7 | 42.92 | 3,247 |
| Echo with a residual trace | 469,162 | 3 | 2,619.0 | 43.29 | 2,905 |
| Larger feedforward layers | 496,790 | 3 | 2,613.3 | 42.51 | 3,282 |
| Nine independent blocks | 985,982 | 3 | 2,669.7 | 43.29 | 2,919 |
| Eight independent blocks | 882,614 | 1 | 2,652 | 43.80 | 3,922 |
| Wider shared blocks | 982,214 | 1 | 2,591 | 42.58 | 2,229 |
| Four passes | 469,142 | 1 | 2,368 | 40.09 | 2,128 |
| Fourteen independent blocks | 9,922,566 | 1 | 2,482 | 43.15 | 609 |
| Local Pawn, legal moves | 942,057 | 1 | 2,173 | 36.24 | 4,890 |

We ran 23 fits from scratch. Each used the same board order, 256 updates of 256 boards, 32 warmup steps, Muon on block matrices and AdamW elsewhere. The first seed was 2601. We added seeds 2602 and 2603 for selected models. We tested the depth switch after seeing early results. Training throughput is the median local rate including tracing and the staged restart. Other work ran concurrently. These comparisons match examples and updates, with different compute costs.

An archive hit means the player chose a move tied for the highest recorded score. Most of these young players' moves were unscored and counted as misses. We separately sampled 512 boards before looking at the proposed moves. Stockfish 19 rejected one impossible position. We scored each distinct proposed move on the other 511 with a fresh 4,096-node search restricted to that move. Engine points measure the mover's estimated win probability plus half the draw probability, scaled to 100. They do not measure wins against Stockfish.

Relative to standard Echo, one pass gained **1.67 points** (95% interval +0.77 to +2.61), the switch gained **1.15** (+0.26 to +2.06) and the trace gained **0.36** (−0.36 to +1.11). The nine-block player gained **0.37** (−0.41 to +1.13). We averaged the three seeds within each board and resampled paired boards 50,000 times. These intervals omit seed uncertainty and adjustment for trying multiple ideas. The one-seed large player needs a longer comparison before it can qualify as a teacher.

### Start both branches from the same weights

Repeating the one-pass run at seed 2601 changed 1,889 choices out of 8,192, even though archive hits went from 2,652 to 2,666. Identical seeds did not give identical training trajectories.

For a separate check, we trained one pass for 128 updates per seed, saved each checkpoint and started both branches from its exact weights and optimizer state. Each got the same 128 remaining batches. Switching to two passes scored 0.28 points per 100 below staying at one (paired 95% interval −0.95 to +0.38 on the same 511 boards). The second pass has no clear advantage at this budget.

## Does an extra pass help a trained player?

We changed only the number of passes at inference for the [older Echo trained on ten million positions](echo-survival.md). It learned with two passes. The public puzzles have been used for development.

| Passes | First move / 10,000 | Full line / 10,000 | Hard / 3,778 | Expert / 1,855 |
| --- | ---: | ---: | ---: | ---: |
| One | 5,910 | 4,458 | 649 | 190 |
| Two | 7,425 | 6,290 | 1,342 | 410 |
| Three | 6,771 | 5,585 | 1,163 | 360 |
| Stop after one at 90% confidence | 7,426 | 6,289 | 1,340 | 408 |

The extra third pass recovered 322 puzzles and lost 1,027. A better question is whether we can tell which positions benefit from another pass. An offline rule stopped when the leading legal move had probability at least 0.90 after one pass. It would have skipped the second pass on 2,203 of 23,251 reference decisions, changed six moves and lost one net solve. That saves at most 4.7% of board block calls here. Reading the policy early adds work. We have yet to measure end-to-end speed or match strength for this rule.

## Three research ideas

1. **Save evidence between passes.** [DeepSeek's mHC paper](https://arxiv.org/abs/2512.24880) studies stable mixing of residual streams. Our [20-weight trace](../../benchmarks/models/stream_echo.py) stores a signed sum of earlier changes to each square. Each block learns how much to read, keep and write where applicable. We used scalar coefficients and omitted mHC's matrix projection. The small early difference does not justify its added cost yet.
2. **Learn when to stop.** [RecurTrace](https://arxiv.org/abs/2609.03379) tested memory across iterations and adaptive stopping in language models. For chess, train a first-pass predictor of whether another pass will improve the move. Compare it with the 90% rule and a random choice of the same number of boards. Charge for the predictor and time complete moves.
3. **Ask the teacher where to explore.** [DeepSeek's V4 report](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) describes combining specialist policies on the student's own trajectories. [Prior-directed exploration in chess](https://arxiv.org/abs/2608.27757) uses a frozen prior to guide self-play and measures tactics and playing strength separately. Our proposed test lets a larger player suggest a move on positions Echo reaches. Play out both options before teaching the result.

## Which suggestions deserve a game?

We checked the [previous 4,096-board development panel](move-edits.md) with existing Stockfish 19 scores at 2,048 nodes per move. Workspace (944,730 weights) and Echo (469,142) had each trained on ten million positions. They agreed on 3,071 boards. Three Workspace picks fell outside the eight scored moves.

- On 668 boards Workspace chose Echo's second move. Adopting that choice gained 1.82 expected points per 100 boards (95% interval +0.16 to +3.53).
- On 354 boards it chose Echo's third through eighth move. Following every suggestion lost 1.99 points (−4.16 to +0.12). At a threshold of five points per 100, 54 choices improved and 67 got worse.
- The latter suggestions still beat a random choice with the same distribution of ranks by 1.83 points (+0.67 to +2.97). With a perfect selector keeping the better move, this advantage fell to 0.58 points (−0.03 to +1.24). The main evidence is that Workspace avoided some poor alternatives.

We computed the expected random choice by permuting ranks among positions with the same number of available candidates up to eight. The paired bootstrap recomputed those frequencies in each of 20,000 samples. This is one pair of checkpoints on reused positions.

## One self-play update

Echo played four games from each of 48 openings. We sampled its first ten decisions per side, then played greedily to a terminal result. Each sampled choice received the mover's result minus the average of the other three games from that opening. One update changed the final 32 weights, keeping average policy KL under 0.0005 nats. A control shuffled outcomes within each opening.

Against the same CompactReply checkpoint, each player took both colors of 64 separate openings. We replayed all 192 training and 384 evaluation games. All finished. We found no shared post-opening placement between the two groups.

| Echo | Wins | Draws | Losses | Points / 128 | Ordinary hits / 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 40 | 55 | 33 | 67.5 | 2,072 |
| Real outcomes | 39 | 58 | 31 | 68 | 2,070 |
| Shuffled outcomes | 39 | 57 | 32 | 67.5 | 2,070 |

The gain over either control was 0.39 percentage points, with a paired 95% interval from −1.56 to +2.34 across openings. Keep the original. One training sample, one shuffle and one update leave substantial uncertainty.

## Before scaling

- At 469K, compare one pass, two passes and the halfway switch through 1M positions. Use the same three seeds and record results at matched elapsed time too. The strict half-Pawn limit is 471,028 weights.
- At 986K, test the nine-block model from scratch and [unroll both passes of a trained Echo](../../benchmarks/models/scale_family.py) into separate blocks. Count the parent training budget.
- Near 10M, [expand Echo to 9,440,942 weights](../../benchmarks/models/grow_echo.py) and compare with a fresh player of exactly that shape. The expanded model preserved all 1,024 sampled training choices in FP32. With both models in BF16, six choices changed. This tests initialization only. The 9,922,566-weight run above used a different shape.
- For self-play, compare the runner-up, a larger player's suggestion and a rank-matched random move on the same fresh positions. Give both branches equal budgets against the same frozen opponents. Include an ordinary training control and shuffled outcomes. Require a positive lower paired score bound on unseen openings and check ordinary boards, complete puzzle lines and inference time before adopting an update.

## Data and reproduction

The first 65,536 rows follow the earlier Echo order for shard zero. We compared training and development placements including every immediate legal child, file reflections and color swaps with rank reflections. No placement crossed the split. A later material audit found three impossible training rows and one in development. The original archive numbers retain these rows.

Among the 180M prospective training rows, 106,749,183 have only one scored move. We found 25,009 impossible promotion counts and 4,865 more after checking bishop square colors. [New input preparation](../../src/gep/data/prepare.py) rejects these cases. Apply `material_mask` to historical arrays before a large run. Retire the earlier move-edit panels before training on their source shard. Keep a separate evaluation set sealed.

From the checkout, use ordered labeled NPZ files kept outside the repository. The [record](../../benchmarks/results/v26-scale.json) includes file hashes, per-seed results, intervals and diagnostics.

```sh
python -m benchmarks.training.scale_screen --train "$DATA/train.npz" --dev "$DATA/dev.npz" \
  --out "$RUNS" --models once staged echo streams half deep --seeds 2601 2602 2603
python -m benchmarks.training.scale_screen --train "$DATA/train.npz" --dev "$DATA/dev.npz" \
  --out "$RUNS" --models untied wide teacher repeat pawn --seeds 2601
```
