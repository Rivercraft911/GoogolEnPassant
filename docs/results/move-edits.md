# Can a second read anticipate a reply?

**Keep Echo as the reference.** Starting from the 10M checkpoint, ordinary policy training gained 79.7 complete lines. Adding a description of the changed squares and training on competing replies gained 78.0. Reversing the reply labels gained 82.3. We have no evidence that the extra supervision improved move selection.

## What we trained

One frozen board encoder produced the same features for all 39 runs. Each run trained the move scorer for 64 updates of 128 positions, using 8,192 distinct boards once. The first seven variants used the same three training orders. Six follow-ups reused those boards and orders. All runs shared one pretrained model and the same initial move scorer.

[EditedEcho](../../benchmarks/models/edited_echo.py) adds 1,024 weights to the 469,142 in Echo. Each candidate changes two to four squares. Two attention maps weight the changes in piece embeddings before the second read. The normalized version divides by the attention on the changed squares, with a floor of 1/64. The encoder and value head stay fixed. The ordinary scorer trains 33,312 weights and the edited version trains 34,336.

## Scores

Every row except the parent averages three orders. A solve requires every White or Black decision on the solver's side of the line. Ordinary hits count matches to a highest-scoring archived move on a separate development panel. A move with no archive score is a miss.

| Training | Full / 10,000 | Hard / 3,778 | Expert / 1,855 | Ordinary / 4,096 |
| --- | ---: | ---: | ---: | ---: |
| Parent at 10M | 6,290 | 1,342 | 410 | 2,072 |
| Ordinary update | 6,369.7 | 1,355 | 402 | 2,066.3 |
| Raw square changes | 6,363 | 1,353.7 | 402.3 | 2,070.7 |
| Normalized changes | 6,368 | 1,353.7 | 403 | 2,069.7 |
| Reply lesson only | 6,367.3 | 1,355 | 402 | 2,065.7 |
| Normalized changes and reply lesson | 6,368 | 1,355.7 | 404.7 | 2,068.3 |
| Same with reversed replies | 6,372.3 | 1,355.7 | 403.3 | 2,067.7 |
| Changes shuffled among legal moves during training | 6,347.3 | 1,346.7 | 402 | 2,067.7 |

The combined model finished 1.7 solves behind the ordinary update. Its paired 95% interval ranged from 11.3 fewer to 7.7 more. Normalized changes beat shuffled changes by 20.7 solves, but the simpler ordinary update still scored higher. Training with the wrong board changes can hurt.

On another 4,096 development boards, we found 404 cases where Echo strongly preferred A and the engine favored B. The combined model never switched to B. Counting other moves, it found a move at least 0.05 expected points better than A on 5.3 of the 404 cases. In 667 cases where the engine supported A, it lost at least that much on 9.0 boards. Every chosen move was among the eight with scores.

## How we tested the reply lesson

1. Use 2,048 confident mistakes, 2,048 supported choices, 2,048 other comparable positions and 2,048 ordinary replay positions. Sample using training scores only.
2. For the first three groups, take two moves and two different opponent replies that are legal after either move. Score all 24,576 combinations with Stockfish 19 at a 4,096-node budget each, keeping the last score without an upper or lower bound. Randomize both axes independently.
3. Keep the [ordinary policy target](../../benchmarks/training/echo_survival.py) over all legal moves. Add the [reply loss](../../benchmarks/training/reply_pairs.py) at weight 0.05 only when the preferred response switches. Increase its weight as the smaller of the two gaps rises from 0.025 to 0.25 expected points. This activated on 2,690 boards.
4. Clip the gradient norm at 1. Use AdamW with weight decay 0.003, four warmup steps, then linear decay. Peak learning rates were 0.0001 for the scorer and 0.003 for the new projection.

We checked 288,619 training placements, including every immediate legal child and all scored continuations. None matched either development panel after checking file reflections and color swaps with rank reflections. The second panel uses earlier teacher labels. Previous distillation runs saw some of these boards, so we used the original 10M parent. Keep both panels excluded from future training. That leaves 85,839 replay rows, including 38,337 eligible for four-way comparisons.

The older reserved set has a separate limitation. Among 6,144 training rows with reply comparisons, 102 shared a placement with an opponent reply position in the earlier two-move or top-eight evaluations. We excluded the old set from pilot grading. No starting position or immediate legal child of an old reserved board matched those training lines.

## Follow-ups

Soft reply targets scored 6,369 with the ordinary scorer, exactly the mean from shuffling those targets between boards. With normalized changes, soft targets scored 6,368.3 and shuffled targets scored 6,369.3.

We also increased the weight of examples where the original favorite lost points to the best scored move. This reduced the number of training mistakes whose target still favored A from 479 to 36 out of 2,048. The resulting player averaged **6,234.3 solves**. Fixing the label conflict alone did not improve generalization.

The [full record](../../benchmarks/results/v25-edits.json) includes every order and the paired comparisons. We averaged orders per puzzle or board before 20,000 paired resamples. Intervals omit variation across pretraining seeds and adjustments for trying multiple methods. We reused the public puzzles and development panels. No blind test or match rating was used.

## Next decision

Test whether updating the board encoder changes how much the student learns. Keep the sample and policy targets fixed. Cross frozen and trainable encoders with ordinary training and the reply lesson. Include shuffled targets if the lesson appears to help. Require fewer costly mistakes, stable ordinary move accuracy and paired games before increasing the training budget.

[V24 example and method](../plan.md) · [Earlier 102,400-board update](echo-survival.md) · [All results](../README.md#results)
