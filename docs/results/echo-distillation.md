# What Echo learned from 102,400 positions

**Keep the original Echo as the reference.** Training the teacher’s preferred move against all legal moves gave the highest overall puzzle score in this batch. Across three training orders it solved 6,312.7 of 10,000, up 22.7. On puzzles rated 1600+ it solved 1,339.3 of 3,778, down 2.7. The range of plausible hard-puzzle effects includes both gains and losses.

## Why so little transferred?

1. **The earlier runs barely moved the scores.** In the previous experiment, 175 training positions clearly favored the alternative. The typical lead for Echo’s original choice was 0.317 in raw policy scores. Its median reduction was 0.016. We checked the gradients. On all 175, the teacher component pushed the scores in the correct direction.
2. **Memorization was possible.** Repeating 355 clear training comparisons for 512 updates let the existing move scorer fit all 355. On 356 separate comparisons, the two losses got 171 and 177 right, compared with 183 for unchanged Echo. This rules out an inability to fit those examples. It leaves a generalization problem.
3. **Large mistakes survived scaling.** On the new test, the original move was clearly worse on 1,816 boards. On 1,308 of those, it started ahead by at least 0.5 in raw policy scores. The full-list winner model reversed zero of those 1,308 in each of three runs. It corrected about 20 smaller mistakes and introduced seven new ones.
4. **Winning a two-move comparison can miss the final decision.** The same model gained 13 correct pair choices. When allowed to choose any legal move, it chose the preferred member of the pair two fewer times than Echo. It chose an unscored third move on 42 clear boards per run. Some third moves could be good. The two scores cannot settle that.
5. **The pair metric also improves with shuffled supervision.** The margin loss reduced the lead of the original favorite even where it was correct. In the encoder pilot, real and shuffled gaps both scored 2,039 on the pair task. Real gaps gave 66 more public solves than shuffled gaps, but just three more than the original Echo. Pair counts alone can mislead.

## Teacher and test design

The frozen 10M Echo proposed A. B was the highest-scored alternative from the archived [Lichess evaluations](https://database.lichess.org/#evals), with Echo breaking ties. On 23,924 training boards the archive had no score for A. We used [Stockfish 19](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) to score both moves independently with a 2,048-node budget per move. The previous learned value correction then estimated the score after each move. It found 41,170 training pairs separated by at least 0.05 expected game points. The remaining pairs still supplied ordinary policy targets.

We evaluated 16,384 separate positions at 8,192 nodes per move. We excluded 5,271 whose parent or either selected child overlapped the training roots or selected children under symmetry. Among the remaining 11,113, the deeper engine separated 3,827 pairs by at least 0.05. The two-move comparison below uses those clear pairs. Exact ties favor A.

| Selector | Right / 3,827 | Agreement |
| --- | ---: | ---: |
| Original Echo | 2,011 | 52.5% |
| 2,048-node search alone | 3,512 | 91.8% |
| Search with the learned correction | 3,503 | 91.5% |

The correction reduced root mean squared error in the score difference from 0.109 to 0.103. Its change in correct choices was −9 with a paired 95% interval of −26 to +8. Both search budgets use the same engine family. This is a measure of agreement, separate from playing strength. A stricter check also removed matches to the teacher’s earlier value data and the original Echo pretraining boards. On 3,766 clear pairs remaining, full-list training gained 12 correct choices over Echo.

## Results across the controls

All 30 student checkpoints use Echo’s original 469,142 parameters and play without search. The first nine variants after the original update 33,312 policy weights. Counts average three matched training orders starting from a common backbone. The final three are single-order pilots updating 460,497 weights, including the board encoder.

**Pair** counts correct forced comparisons. **Top** counts when the preferred member ranked first across all moves. **Other** counts when a third move ranked first. Ordinary agreement uses 32,768 development boards. The public set has 10,000 puzzles, including 3,778 hard puzzles rated at least 1600. The extra panel contains 2,048 different puzzles rated 2000+. Puzzle counts require the entire line.

| Method | Pair | Top | Other | Ordinary | Public | Hard | Extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Echo | 2,011 | 2,011 | 0 | 16,423 | 6,290 | 1,342 | 468 |
| Archived scores only | 2,017.7 | 2,006.3 | 40 | 16,426 | 6,299 | 1,336.7 | 459.7 |
| Soft pair comparison | 2,017.7 | 2,005.7 | 41 | 16,433.3 | 6,306.7 | 1,338.7 | 457.3 |
| Required lead of 0.5 | 2,034.7 | 1,983 | 132.3 | 16,424.3 | 6,277.7 | 1,328 | 458 |
| Required lead without archive labels | 2,025.3 | 1,989.3 | 103.7 | 16,419 | 6,290.7 | 1,334.3 | 460.7 |
| Shuffled teacher gaps | 2,042.3 | 1,994 | 123.3 | 16,387.3 | 6,216.7 | 1,317.7 | 459 |
| Winner against all legal moves | 2,024 | 2,009 | 42 | 16,425.7 | 6,312.7 | 1,339.3 | 460.3 |
| Search winner without correction | 2,024.3 | 2,010.3 | 41.7 | 16,431 | 6,305.7 | 1,337 | 461.3 |
| Soft targets against all moves | 2,019 | 2,006.7 | 41.7 | 16,436.3 | 6,305.7 | 1,339 | 460.7 |
| Reward total pair probability¹ | 2,020.3 | 2,009 | 38 | 16,426.7 | 6,302 | 1,339 | 462 |
| Encoder + archive | 2,018 | 2,005 | 45 | 16,422 | 6,303 | 1,338 | 461 |
| Encoder + required lead | 2,039 | 1,995 | 121 | 16,435 | 6,293 | 1,338 | 455 |
| Encoder + shuffled gaps | 2,039 | 1,999 | 112 | 16,354 | 6,227 | 1,322 | 459 |

¹ This control rewards total probability on the two proposals, with no label for which proposal is better. The teacher’s confidence determines the weight.

Each pass used the same 102,400 fresh positions, 400 AdamW steps and batches of 256. The archive target mixes 25% archived move probabilities with 75% of Echo’s original policy. The full-list winner variant mixes 35% of the teacher’s preferred move into that target on clear positions. The other comparisons test smooth pair preferences, a required score lead, the effect of removing archive labels, and full-list normalization. No puzzle targets entered this batch. The encoder pilots left the value output layers fixed. Their shared inputs could still change.

### Paired differences

Positive counts favor the first method. Parentheses give 95% intervals from 20,000 paired draws. On the fresh comparison set we resampled connected groups of positions sharing a root or child. For puzzle panels we resampled entire puzzles. Training orders were averaged within each item first. These exploratory intervals omit backbone variation and multiple-comparison corrections. The public and extra panels have been used in earlier development.

| Change | Pair | Top | Public | Hard |
| --- | ---: | ---: | ---: | ---: |
| Full-list winner vs original | +13.0 (+4.0 to +22.6) | -2.0 (-13.4 to +9.3) | +22.7 (+5.7 to +40.0) | -2.7 (-13.7 to +8.0) |
| Full-list winner vs archive | +6.3 (+1.0 to +12.3) | +2.7 (-4.7 to +10.0) | +13.7 (+2.7 to +24.3) | +2.7 (-4.7 to +10.0) |
| Learned correction vs search alone | -0.3 (-3.0 to +2.0) | -1.3 (-4.3 to +1.7) | +7.0 (+1.3 to +13.0) | +2.3 (-1.7 to +6.7) |
| Soft comparison vs archive | +0.0 (-3.0 to +3.3) | -0.7 (-4.7 to +3.3) | +7.7 (+2.0 to +13.7) | +2.0 (-1.7 to +6.0) |
| Soft full list vs pair mass | -1.3 (-3.7 to +0.7) | -2.3 (-5.7 to +0.3) | +3.7 (-2.3 to +9.3) | +0.0 (-4.7 to +4.3) |
| Required lead vs shuffle | -7.7 (-20.0 to +4.3) | -11.0 (-25.6 to +3.3) | +61.0 (+35.7 to +86.7) | +10.3 (-6.3 to +26.7) |
| Encoder update vs shuffle | +0.0 (-15.0 to +15.0) | -4.0 (-22.0 to +14.0) | +66.0 (+35.0 to +98.0) | +16.0 (-5.0 to +38.0) |

## Compute and next test

The SSD holds the inputs, labels, logs and checkpoints. Modal received public board positions, legal move strings and scoring code. It generated the training searches in about 72 seconds. The four jobs used 2,714 worker-seconds in total, about $0.04 in CPU and memory at [listed rates](https://modal.com/pricing) before overhead or credits. This is an estimate. The archive verification separately confirmed 180 million unique training boards, including 73,250,817 with multiple scored moves. Echo has only seen the selected 102,400 new boards in these runs.

**Next test.** On new training positions, have the teacher score Echo’s strongest several legal alternatives, including the third moves that displace both proposals. Revisit positions where Echo confidently preferred the losing move. Keep a matched archive-only control and evaluate on new games before promoting a model.

[Benchmark results](../../benchmarks/results/v20-distillation.json)

[Back to results](../README.md#results)
