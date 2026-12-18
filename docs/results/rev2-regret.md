# Does identifying costly moves help Blunder?

**The L1-long student did not improve in direct play.** Training the right move penalties gave a small advantage over shuffled penalties on archive loss. It failed the [requirement to outplay both controls](../training/rev2-live.md#regret-under-the-selected-teacher).

## What the extra loss teaches

The [temporary head](../../benchmarks/training/rev2_regret.py) predicts how much worse each scored move is than the best recorded move on the same board. Multiply its loss by 0.25. Keep the ordinary policy and value losses on all positions. Remove the 33 training weights at export. The resulting player has 469,142 weights and makes one greedy choice in one network call.

The [5M training prefix](../training/rev2-hybrid.md#what-the-new-players-learn) includes 1,800,423 boards with genuinely different recorded scores. A further 253,568 have multiple scores that tie. Another 2,946,009 have a single score and cannot contribute to this loss. The shuffled control keeps the same scored moves and gap distribution within each board. It breaks the association between the size of a gap and the move that caused it.

All three players use 80% teacher policy, 20% archive policy and archive value. Use the same Metal backend, batch 512, BF16, 256 warmup steps and 9,770 Muon updates for each seed. Play both colors from the same 96 starts and resample their 49 four-ply families together. Each match has 384 games. Intervals condition on the fitted pairs. The ordinary student also appeared in the [teacher transfer test](rev2-transfer.md), so the repeated games against common rivals provide no independent replication.

## L1-long policy targets

All [4,608 games](../../benchmarks/results/v63-regret-l1-screen.json) finished. Columns show match points as a percentage of games.

| First player vs second | Seed 6341 | Seed 6342 | Pooled | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Real gaps vs ordinary | 45.83% | 50.00% | 47.92% | 44.81–51.18% |
| Shuffled vs ordinary | 47.66% | 49.74% | 48.70% | 44.78–52.91% |
| Real gaps vs shuffled | 52.08% | 52.34% | 52.21% | 48.96–55.06% |

| Player | Pawn | L1-long | Stockfish 64 nodes | Puzzle lines | Wins converted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 36.20% | 23.44% | 55.08% | 66.54% | 61.52% |
| Real gaps | 34.64% | 20.57% | 56.77% | 66.90% | 66.80% |
| Shuffled | 38.15% | 20.83% | 55.60% | 66.56% | 66.60% |

The [paired comparison](../../benchmarks/results/v63-regret-l1-direct.json) explains why the five-point increase in conversion deserves caution. Relative to shuffled gaps the advantage was just 0.20 percentage points (95% interval −4.49 to +4.88), and its sign reversed between seeds. On the 8,192 ordinary positions, real gaps reduced archive cross-entropy by 0.0058 nats relative to shuffled gaps (−0.0108 to −0.0009). That gain in predicting the archive has yet to translate into better play against ordinary Echo.

Puzzle lines cover 10,000 familiar positions. Winning and drawn four-piece panels each contain 256 starts. All six players held every drawn start. The engine used 64 requested nodes per move. These are development checks only.
