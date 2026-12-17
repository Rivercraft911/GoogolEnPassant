# Can Echo learn which move to trust?

**Keep the original Echo as the reference.** The small players improved on the public puzzle set, mostly on easier puzzles. The evidence for a hard-puzzle gain from combining the three ideas is weak. Independent scoring gained 68 public solves, compared with 56 for the three ideas together.

## What we trained

Each student starts with the same 469,142-parameter Echo trained on 10 million positions. The new head stores 1,845 weights, bringing the total to **470,987**, just below half of Pawn’s 942,057. The independent control uses 1,388 of those new weights because it skips the two comparison rounds. We froze the original Echo. Every student uses one board encoding at play time. No search or teacher runs during play.

1. **Compare eight moves.** The model reads the squares involved in each move and Echo’s predicted replies. Two rounds of shared computation let each move compete with its rivals. The independent control skips those rounds.
2. **Distill a larger teacher.** A 3,973,686-parameter teacher learned from ordinary boards and a separate pool of Echo vs CompactReply disagreements. We mixed its move probabilities into the student targets. A separate experiment added direct pairwise preferences from [Stockfish 19](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19).
3. **Learn from games.** On 128 disagreements we forced both choices and played each out against two opponents with two random streams. All 1,024 games reached a verified finish. Only 96 positions yielded a nonzero preference. We also shuffled the outcomes across boards to test whether the results carry useful information.

## Results

Values are counts averaged across three matched head seeds. Echo and the teacher each ran once. The hard set contains 3,778 puzzles rated 1600+, including 1,855 expert puzzles rated 2000+. Starts count correct first decisions. Solves require every decision. Extra expert uses 2,048 separate 2000+ puzzles. Ordinary hits count agreement with the best available score on 32,768 development boards.

| Model | All 10,000 | Hard starts | Hard solves | Expert solves | Extra expert | Ordinary hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Echo at 10M | 6,290 | 2,220 | 1,342 | 410 | 468 | 16,423 |
| Independent scoring | 6,358 | 2,235.7 | 1,355 | 406.7 | 473.3 | 16,414.3 |
| Two rounds of comparison | 6,350.7 | 2,232 | 1,352.3 | 406.7 | 476.7 | 16,413 |
| Comparison + distillation | 6,351.3 | 2,233.7 | 1,353.7 | 407 | 476.7 | 16,414.7 |
| Comparison + game outcomes | 6,344.3 | 2,234 | 1,348 | 405.3 | 476.7 | 16,411 |
| Comparison + shuffled outcomes | 6,347.3 | 2,231 | 1,352 | 409.3 | 474.3 | 16,415.7 |
| Comparison + distillation + games | 6,346 | 2,234 | 1,351 | 406.3 | 477.7 | 16,409.7 |
| Comparison + direct engine scores | 6,335 | 2,229.3 | 1,346 | 406.3 | 473.7 | 16,412.7 |
| All three + direct engine scores | 6,324.3 | 2,226.7 | 1,345.3 | 408.3 | 470 | 16,424.7 |
| Larger teacher alone | 6,288 | 2,218 | 1,340 | 409 | 468 | 16,428 |

## What changed

These are differences in counts. Parentheses give 95% paired bootstrap intervals across items, averaging the three heads together on each item first. The intervals omit backbone-seed uncertainty and multiple-comparison adjustments. The public and extra expert panels have been used for development. The blind set stayed closed.

| Comparison | Public | Hard | Extra expert | Ordinary |
| --- | ---: | ---: | ---: | ---: |
| Three ideas vs Echo | +56.0 (+38.7 to +73.7) | +9.0 (-2.3 to +20.7) | +9.7 (+1.0 to +18.7) | -13.3 (-36.0 to +9.3) |
| With direct engine scores vs Echo | +34.3 (+20.7 to +49.0) | +3.3 (-5.3 to +12.0) | +2.0 (-5.3 to +9.3) | +1.7 (-18.7 to +22.0) |
| Comparison vs independent scoring | -7.3 (-14.0 to -0.7) | -2.7 (-7.7 to +2.7) | +3.3 (-0.7 to +7.7) | -1.3 (-13.3 to +10.7) |
| Adding distillation to comparison | +0.7 (-1.7 to +3.0) | +1.3 (-0.3 to +3.3) | +0.0 (-1.0 to +1.0) | +1.7 (-1.7 to +5.0) |
| Real vs shuffled game outcomes | -3.0 (-11.7 to +6.0) | -4.0 (-10.7 to +2.7) | +2.3 (-2.0 to +7.0) | -4.7 (-18.0 to +8.7) |

**Where the three-way model improved.** Easier puzzles accounted for 47 of 56 extra solves. On the 3,778 hard puzzles the model found 14 more correct first moves. The number of lines lost after a correct start rose by five, leaving nine extra full solves. The hard-solve interval includes zero. On the public 2000+ subset the model lost 3.7 solves, while the separate expert panel gained 9.7. These results warrant another independent test.

**The teacher rarely changed the choice.** Among 1,023 disagreements reserved from both adaptation runs, the teacher preferred the other proposal only three times. On the 365 with a clear engine preference, the teacher got 193 right and unmodified Echo got 192. This is a forced comparison of two options drawn from earlier training data. It cannot establish playing strength.

**Next experiment.** Give the teacher many more comparisons on training boards. Ask it to predict the difference between the two outcomes directly, without adding Echo’s original score to the prediction. Check that it beats Echo on fresh pairs before distilling again. Keep self-play experimental until it beats the shuffled control. Use paired matches with colors reversed before replacing the player.

## Run notes

- Each student took 128 AdamW steps over 16,378 valid examples, including 3,072 expert first moves. Seeds 1801–1803 change the new weights and example order. For each board, the archived move targets carried 25% of the weight. Echo supplied the remaining 75% in the controls. In the distillation experiments, Echo supplied 25% and the teacher supplied 50%. Direct comparison and game losses were additional terms.
- The teacher used 16,380 valid visits, including two passes over its own 1,024 pairs. Engine comparisons used a requested 2,048 nodes per move. Only score gaps of at least 0.05 expected game points contributed a pairwise engine loss. There were 359 such teacher pairs and 351 student pairs.
- A source audit found 114 impossible promotion inventories in the 500,000-position shard. We reran all adjustments with six student boards and four teacher boards excluded. One further position was excluded from pair evaluation. This check cannot establish full legal reachability. The pretrained backbone remained unchanged.
- We exported six standalone models, one for each seed with and without the extra direct engine loss. Each occupies 1,893,058 bytes and reproduced all three outputs exactly on 48 boards after reloading. All weights, caches and game records remain on the SSD.

[Benchmark results](../../benchmarks/results/v18-echo-eight.json)

[Back to results](../README.md#results)
