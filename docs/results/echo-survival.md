# When one move saves the position

**Echo solved 6,499 of 10,000 public puzzles and 1,390 of 3,778 hard puzzles**, averaged over three training orders. The original solved 6,290 and 1,342. The new player has the same 469,142 parameters and scores all legal moves in one pass. The extra work happens during training.

The strongest lead is to spend more of the training signal on boards where one move stands out and the student overlooks it. The evidence supports better decisions on close calls. Confident mistakes and expert play remain open problems. Keep the original Echo as the reference for playing strength.

## A move you can try

[Puzzle 3aGwk](https://lichess.org/training/3aGwk) was rated 1752 in the evaluation file. White to move after Black played …Rf8.

```text
5r2/ppp1n2p/1b1p1N1p/5b2/5P1k/2P3R1/PP4PP/2K2R2 w - - 1 25
```

Echo originally chose **25. Nxh7**. The rook sacrifice was second, just 0.039 behind in its raw move scores. All three updated models chose **25. Rh3+ Bxh3 26. g3#** on the prescribed line. The bishop leaves f5 to take the rook, and White’s pawn delivers mate. The grader supplies Black’s reply. All three checkpoints were loaded again to verify the first move.

## What changed

1. **Find the student’s real alternatives.** On 102,400 ordinary training positions, keep the original Echo’s eight highest-ranked legal moves, or all moves if fewer exist. Also retain the best archived alternative if it falls outside that list.
2. **Test what happens next.** Stockfish 19 searched each candidate with a 2,048-node budget. From 204,800 previous and 583,555 new scores, 15,804 boards had another option that beat both previously scored choices. On 4,592 the advantage reached at least 0.05 expected game points. Scores count a win as one and a draw as half.
3. **Concentrate the corrections.** On every board, rehearse a mix of 75% original Echo probabilities and 25% archive probabilities. Add an extra lesson only when one scored candidate leads the next by more than 0.025 expected points. Emphasize it more when Echo initially gave it little probability. This activated on 37,275 boards. Being best among the tested candidates does not prove it was the only good legal move.
4. **Train the whole decision path.** Each run started from the same 10M Echo and took 400 updates of 256 boards. We updated 460,497 weights, including the board encoder at one eighth of the policy learning rate. We froze the value head. No puzzle ratings, solution lines or game outcomes from the evaluation panels entered this training. It is engine distillation with replay. No reinforcement learning or self-play was used in this round.

The three runs used different training orders, 2001–2003. They share one pretrained model. Each saw an additional 102,400 boards, so the original 10M checkpoints below are the fair comparison at equal position counts.

## What the controls tell us

| Training change | All / 10,000 | Hard / 3,778 | 2000+ / 1,855 | Extra 2000+ / 2,048 | Ordinary / 32,768 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Echo | 6,290 | 1,342 | 410 | 468 | 16,423 |
| Predict which reply goes with which move | 6,309.7 | 1,337 | 404.7 | 461 | 16,417.7 |
| Distill two larger peers with the earlier teacher | 6,328.7 | 1,342.7 | 414.7 | 461.3 | 16,407.7 |
| Repair probabilities using two scored moves | 6,311.7 | 1,338.7 | 408.7 | 463.7 | 16,440 |
| Repair using the wider list | 6,314.7 | 1,332.7 | 409.3 | 460 | 16,412.7 |
| Wider list with shuffled board weights | 6,306.3 | 1,327 | 406 | 464.3 | 16,406 |
| Wider list with targeted board weights | 6,455.7 | 1,370.7 | 410.7 | 474 | 16,354.3 |
| Targeted corrections plus replay, policy only | 6,458 | 1,380.7 | 412.7 | 475 | 16,371 |
| **Same recipe, encoder and policy** | **6,499** | **1,390** | **414.7** | **478.3** | **16,373** |

Hard means a starting rating of 1600 or above. The score requires every solver move in the line. The 2000+ public subset is contained within hard. The extra set uses separate games. Ordinary is agreement with a highest-scoring archived move. It does not measure Elo.

- **Which boards get extra weight matters.** Keeping the same targets and shuffling only the extra weights cost 43.7 hard solves versus targeted weighting. The paired 95% interval for the advantage was +26 to +61. The further increase from updating the encoder was +9.3 versus policy-only replay, with an interval of −5.3 to +24. The encoder contribution remains uncertain.
- **The final model gained 209 overall and 48 hard solves** versus its parent. Paired intervals were +175 to +243 and +27 to +69. Ordinary agreement declined by 50 boards, or 0.15 percentage points, with an interval of −105 to +5 boards. Ordinary cross-entropy worsened from 1.6659 to 1.6696. On the extra expert set, the gain of 10.3 had an interval of −4.7 to +25.7.
- **Most gains were close calls.** Across the three runs, 273 hard lines changed from a miss to a solve and 129 went the other way. These counts include repeated puzzles across runs. On 269 of the 273 gains, every previously missed move was less than 0.5 raw score units behind the favorite. On 258, the accepted moves were already in the top two. The intersection across all three runs contained 64 gains and 30 losses. Of the 273 gains, 156 had failed on the first move and 117 only later.
- **Predicting a reply is a separate skill.** Given two different engine replies on 9,219 reserved boards, the trained maps matched them to their candidate moves 67.5% of the time, up from 55.4%. Hard solves fell by five. The test gives the model both possible answers. Predicting exact reply squares without options remained weak.
- **Deep mistakes persisted.** On 1,308 separate comparisons where Echo favored its original move by at least 0.5 and a deeper search favored the alternative by at least 0.05 expected points, each final run reversed zero. A shuffled-score control reversed two per run on average. On a second diagnostic using the wider set of moves, the average expected points lost to the best scored choice went from 0.05746 to 0.05804. That difference was inconclusive. The two diagnostics draw from the same reserved pool.

We scored the wider diagnostic at 8,192 nodes per move on 4,096 reserved boards. We excluded another 573 where a board or selected child matched the expanded training set under placement symmetries. The remaining 3,523 boards formed 3,485 groups. All students’ unrestricted choices fell within the original eight on these boards. The earlier two-move diagnostic retains its previous overlap filter for continuity.

## How the 10M run ended

| Model at 10M | Parameters | All | Hard | Ordinary |
| --- | ---: | ---: | ---: | ---: |
| Workspace | 944,730 | 6,528 | 1,444 | 16,680 |
| Reply | 906,363 | 6,474 | 1,408 | 16,653 |
| Echo | 469,142 | 6,290 | 1,342 | 16,423 |
| Compact | 531,258 | 6,337 | 1,340 | 16,422 |
| CompactReply | 469,851 | 6,191 | 1,290 | 16,343 |
| Local Pawn, legal moves | 942,057 | 6,173 | 1,279 | 16,463 |
| Local Pawn, all square pairs | 942,057 | 6,121 | 1,261 | 16,273 |

At equal position counts, Echo beat local legal-move Pawn by 63 hard solves with 49.8% of its parameters. **Released Pawn** scored 7,464 overall and 1,812 hard in the archived public evaluation. Its training budget differs. The new Echo still trails it by 422 hard solves. Even the strongest 10M checkpoint falls well short of the 3,590 solves required for 95% on this hard subset.

## Next experiment

Train Echo to predict what would refute its favorite, then let that prediction change the score. On positions where it confidently picks a losing move, play its favorite and a stronger alternative through the opponent’s reply. Use the difference between the resulting board evaluations as a training target. Compare against the same training with the two futures swapped and with a move-only teacher. Use fresh pretraining seeds and a new sealed set of costly mistakes. Check color-swapped games before replacing the reference player.

These are exploratory comparisons. The same public and extra panels have informed several rounds of experiments. Intervals use 20,000 paired resamples of whole puzzles, boards or related board groups, averaging training orders together. They omit pretraining-seed variation and adjustment for trying several methods. The scheduled 10M trainer completed its own final evaluation. None of its blind metrics entered these comparisons.

The Mac ran the training and saved all checkpoints on the SSD. Modal scored public positions and moves using CPU workers. The two new jobs used about $0.08 of estimated CPU and memory before overhead or credits.

[Benchmark results](../../benchmarks/results/v21-survival.json)

[Back to results](../README.md#results)
