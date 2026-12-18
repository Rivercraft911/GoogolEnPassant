# L1-long transfers better to Blunder at 5M

**Keep L1-long for the next comparison.** The [larger teacher](rev2-teacher.md) chose stronger moves on an offline panel. Its students lost to the L1 students on both seeds of the larger development match. They also solved 3.47 percentage points fewer puzzles.

[Measurements](../../benchmarks/results/v63-transfer.json) · [Decision rule](../training/rev2-live.md) · [Results builder](../../benchmarks/reporting/rev2_transfer.py)

## Matched games

We trained four 469,142-parameter Echo students from scratch on Metal. Both 5M runs at each seed shared initialization, order, 9,770 updates of batch size 512 including short tails, and the archive value target. A teacher supplied 80% of the policy target and the archive supplied 20%. The students used one forward call and greedy legal choice. Only Stockfish searched.

Each score is the fraction of match points. Both colors and seeds share the starts. The 95% intervals resample four-ply opening families. They condition on two trained pairs. The primary development comparison uses 320 distinct families, each with a close starting evaluation. The 96-start screen contains 49 families. These are development games.

| Match | Games | Seed 6341 | Seed 6342 | Pooled | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| BT4 student vs L1 student, 320 starts | 1,280 | 47.73% | 41.88% | 44.80% | 43.01–46.64% |
| BT4 student vs Pawn, 320 starts | 1,280 | 33.20% | 31.95% | 32.58% | 30.74–34.45% |
| L1 student vs Pawn, 320 starts | 1,280 | 35.86% | 36.17% | 36.02% | 34.18–37.81% |
| BT4 student vs L1 student, screen | 384 | 45.31% | 47.40% | 46.35% | 42.73–50.26% |
| BT4 student vs Pawn, screen | 384 | 32.81% | 29.69% | 31.25% | 28.08–34.54% |
| L1 student vs Pawn, screen | 384 | 37.24% | 35.16% | 36.20% | 33.24–39.44% |
| BT4 student vs L1-long, screen | 384 | 17.97% | 14.84% | 16.41% | 13.90–19.22% |
| L1 student vs L1-long, screen | 384 | 21.35% | 25.52% | 23.44% | 20.06–26.99% |

BT4's students scored 254 wins, 639 draws and 387 losses against the L1 students in the 1,280-game comparison. Against Pawn, the paired difference on the larger book was −3.44 pp (−5.74 to −1.09). On the screen Stockfish 19 at 64 requested nodes per move gave scores of 52.99% for the BT4 students and 55.08% for the L1 students. That paired difference was uncertain (−6.56 to +1.52 pp). Stockfish at this budget is a weak tactical check.

## What transferred

The students played both colors on the 96 starts at each checkpoint. Separately, Stockfish 19 scored their chosen moves at 4,096 nodes on the same 2,048 decisions used in teacher selection. Half the positions had at most 12 pieces. The final two columns measure expected points per 100 decisions for BT4 students minus L1 students.

| Boards seen | BT4 student vs L1 student | Stockfish difference | 95% interval |
| --- | ---: | ---: | ---: |
| 1M | 41.80% | −0.14 | −0.43 to +0.16 |
| 3M | 48.31% | −0.30 | −0.56 to −0.05 |
| 5M | 46.35% | −0.36 | −0.56 to −0.17 |

A clue comes from the 715 positions where the teachers disagreed. Across two seeds, the BT4 students picked BT4's move 434 times and the L1 students picked it 348 times. **85 of the 86 net extra matches came where Stockfish gave the teachers equal points.** On the 108 boards favoring BT4 the net gain was only two choices. On the 62 favoring L1 there was one fewer. This is a descriptive breakdown of a familiar panel. It suggests testing corrections where a move has a measurable consequence.

## Other development checks

| Measure | BT4 students | L1 students | Difference with 95% interval |
| --- | ---: | ---: | ---: |
| Archive move loss, 8,192 boards | 1.72784 | 1.64884 | +0.07900 (+0.07178 to +0.08614) |
| Archive agreement | 49.00% | 50.16% | −1.17 pp (−1.74 to −0.59) |
| Complete puzzle lines, 10,000 | 63.08% | 66.54% | −3.47 pp (−4.00 to −2.94) |
| Wins converted, 256 | 62.89% | 61.52% | +1.37 pp (−3.91 to +6.64) |
| Draws saved, 256 | 100% | 100% | 0 pp (0 to 0) |

The draw test saturated. Conversion remains uncertain. Update time totaled 2,192 seconds for BT4 students and 2,242 seconds for L1 students. This excludes generating labels. These results apply to this blend, size and budget. Larger students, longer training or a different use of the stronger teacher could change the outcome.

## Recheck

Use the [matched runs](../training/rev2-hybrid.md) on the external drive. The results builder checks the final and intermediate student identities, expected game lists, opening hashes and engine grading files. It reads the public diagnostics and development matches only. From the checkout with the training environment active, run the following with a fresh output path.

```sh
"$P" -B -m benchmarks.reporting.rev2_transfer --work "$W" --out "$V/check/teacher-transfer.json"
```
