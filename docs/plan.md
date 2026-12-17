# Can Echo see what its move changes?

The [first pilot](results/move-edits.md) used 8,192 screened positions per run. The larger comparisons below remain proposals.

Give every legal move a second look at the squares it changes. Start with the 469,142-parameter Echo and keep the player below half of Pawn's 942,057 weights. Train it to recognize when its move changes the opponent's best response.

## A move the current model misses

[Play this position as White](https://lichess.org/analysis/standard/6k1/1b3p2/pp4q1/8/P7/4Q1KP/1P2p1P1/R3R3_w_-_-_0_1). The queen on g6 gives check. The 10M Echo gives **Kh2** 60.7% of its policy probability. Black has **Qxg2#**. Echo's fourth choice, **Kh4**, gets 7.6%.

Both black replies below are legal after either king move. The numbers estimate White's expected points, with 1 for a win and 0.5 for a draw. Black wants the lower number.

| White plays | Black plays Qxg2 | Black plays Qh7 |
| --- | ---: | ---: |
| Kh2 | **0.00 (mate)** | 1.00 |
| Kh4 | 1.00 | **0.50 (check)** |

Black's dangerous reply changes with the king move. A player that always fears Qxg2 can miss the difference. These are engine estimates at a fixed search budget. Only the immediate checkmate is conclusive.

## How often does that happen?

We revisited the [earlier two-move test](results/echo-distillation.md). Echo preferred move A over an archived alternative B by at least 0.5 raw score units. Stockfish 19, given 8,192 nodes per move, favored B by at least 0.05 expected points on **1,308** of those boards.

- Echo ranked B outside its top two on **997 boards (76.2%)** and outside its top eight on 154. Its median rank was fourth. A two-move chooser cannot select B on those 997 boards. Another good move might still be in the top two.
- On **626** boards the two engine replies differed and both remained legal after either move. We scored all four combinations again with a 16,384-node budget per forced reply. On **318 of 626** boards each original reply beat the other by at least 0.05 for its own move. Two more had a clear switch in the reverse direction.
- The same test confirmed the original reply pairing on **303 of 755** comparable boards where the engine supported Echo. A change in the best reply alone cannot tell us that Echo went wrong.

These groups come from an existing diagnostic, including its original floating-point thresholds. We kept the last score without an upper or lower bound for each of 5,524 searches. [Counts and scoring details](../benchmarks/results/v24-replies.json)

A later audit found 46 of these 1,381 examples shared at least one placement with earlier pretraining or teacher data when we included all four continuations. Removing those examples left the same pattern, with 314 of 613 confirmed switches on mistakes and 292 of 722 on supported choices. Treat this as a diagnostic. We used separate development panels for the [pilot](results/move-edits.md).

## The change to test

[Echo](../src/gep/models/echo.py) asks two questions about each candidate move. Its queries change between reads, but the underlying board stays the same. We can show it which squares change without running the entire board encoder again.

1. On each affected square, subtract the old piece embedding from the new one. Include captures, the rook in castling, the captured pawn in en passant and the queen on promotion.
2. Weight those differences by each query's first attention map. Send the result through one shared projection from 96 channels to 8 to 32. Add it to the move's first summary before the two queries exchange information. Leave the four shared slots alone.
3. Start the final projection at zero so the original policy is preserved. With no biases, the two matrices add **1,024 weights** for a total of **470,166**. The extra arithmetic still costs time.

The initial prototype matched the 10M Echo on seven boards and 99 legal moves before training. See the [pilot results](results/move-edits.md) for the trained comparisons.

## Train on consequences

On fresh training boards, take two candidate moves and two plausible replies. When both replies are legal after both moves, score all four continuations. Randomize the candidate and reply order independently. Teach Echo's existing reply scores how the relative danger of the two replies changes between moves. An unconditional preference for one reply cancels out in that difference.

Keep training the main policy over all legal moves, using evaluations where the opponent can choose any reply. Two selected replies can both miss the strongest defense. Retain ordinary boards and cases where Echo is already right. Use measured score gaps to weight the extra lesson. Ignore missing or uncertain reply labels. During play, the student gets only the board and legal moves.

## Order of experiments

| Stage | Comparison | Decision |
| --- | --- | --- |
| Small pilot | Start from the same 10M parent. On the same 102,400 training boards, switch the board change and reply lesson on and off independently. Run all four combinations in three matched training orders. | Compare each ingredient with the ordinary update. Swap the reply labels across moves as a negative control. Also try shuffling the square changes among moves. |
| Fresh starts | Compare the strongest pilot and the baseline at 2M positions with three independent initialization seeds. Repeat at matched training time. | Keep a change only if it fixes more costly errors than it introduces on fresh boards. Check agreement on ordinary positions, complete hard lines and moves per second. |
| Longer run | Take the surviving comparison to 10M. Play both colors from the same openings against several opponents. | Review uncertainty on game scores and ordinary accuracy before committing to 180M. |

Keep the extra labels fixed across the pilot runs. Validate the training data split by board family before generating labels. Choose checkpoints on development boards and open a fresh evaluation set once. Measure the actual move chosen from all legal moves. [Better reply matching alone](results/echo-survival.md) previously cost five hard solves.

If the student learns this distinction, replace the engine labels on a separate training sample with outcomes from paired self-play. Start each pair from the same board, swap colors across opponents and keep the openings and time budget fixed. Compare the student with one trained on shuffled outcomes before expanding self-play.

### What about more passes?

On the [distilled ChessFormer](results/sub-million.md), pass four fixed 242 lines and spoiled 153 that pass three had solved. Always taking pass four scored 8,000 of 10,000. Choosing the more confident of the last two predictions scored 7,995. Stopping at pass three when passes two and three agreed scored 7,946. These rules were evaluated on cached decisions, so they tell us nothing about latency.

Test deeper recurrence separately. Compare two and four board passes from scratch with a prediction after each pass. Track corrections and regressions as well as final accuracy. A learned rule for revising a move is worth testing only if it beats the fixed final pass at a comparable time budget.

[Source guide](../src/gep/README.md) · [Current scores](results/sub-million.md) · [Documentation](README.md)
