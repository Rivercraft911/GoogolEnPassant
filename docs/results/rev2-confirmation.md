# Independent 10M matches

**Book passed.** The 982,214-parameter blend scored **61.20%** against its matched archive control. All three seed pairs cleared 55%. The interval for every puzzle and endgame measure cleared the allowed drop. Blunder needs its own result before the recipe qualifies at both sizes.

[Decision and hashes](../training/rev2-confirmation.md) · [Book grade](../../benchmarks/results/v63-confirmation-book.json) · [Development comparison](rev2-replication.md) · [GPU costs](rev2-cuda.md#what-the-full-gpu-experiments-cost)

## What changed

Each pair started with identical tensors and saw the same 10M positions in the same order. Both used two passes through ordinary Echo, batch 512, 256 warmup steps and 19,540 Muon updates. Both kept the archive value target. The candidate replaced 80% of the archive policy with L1-long's probabilities for all legal moves. In a game the student makes one network call and selects its highest-scoring legal move. It never queries the teacher or searches the board.

We [selected the candidate](rev2-replication.md) on separate openings and seeds, then froze both sizes before opening either confirmation set. Each size uses 256 new starts, half from an opening policy and half from random legal moves. Points include half a point per draw. The 95% intervals resample openings 20,000 times after averaging colors and seeds. They measure opening uncertainty for these players. Each size needs 55% overall, a lower bound above 50%, and a majority of seed pairs above 50%.

## Book

| Seed | Wins | Draws | Losses | Score | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6221 | 188 | 249 | 75 | 61.04% | 58.11–63.87% |
| 6222 | 199 | 245 | 68 | 62.79% | 59.96–65.63% |
| 6223 | 182 | 248 | 82 | 59.77% | 56.93–62.60% |
| All | 569 | 742 | 225 | **61.20%** | **59.67–62.76%** |

All 1,536 games finished. An additional check grouped starts by their placement after four plies. Each of the 256 starts had a different prefix, so that interval was unchanged.

| Sealed test | Cases | Archive | Blend | Change, points per 100 | 95% paired interval | Allowed drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete puzzle lines | 8,192 | 45.61% | 53.81% | +8.21 | +7.55 to +8.87 | 1 |
| Won endings converted | 1,024 | 60.42% | 76.43% | +16.02 | +13.77 to +18.26 | 2 |
| Drawn endings held | 1,024 | 100% | 100% | 0 | 0 to 0 | 2 |

Each test averages three fits on the same cases. The intervals resample cases with the three seeds together. All six players saved every draw, so this panel gives little information about harder defensive positions.

### How long were the solved lines?

The [additional breakdown](../../benchmarks/results/v63-lines-book.json) was specified after the first two Book matches and has no effect on qualification. Solver decisions exclude the replies supplied by the puzzle.

| Solver decisions | Cases | Archive solved | Blend solved | Change, points per 100 | 95% paired interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two | 3,790 | 59.24% | 67.27% | +8.03 | +7.09 to +8.94 |
| Three | 3,226 | 37.54% | 45.79% | +8.26 | +7.18 to +9.35 |
| Four or more | 1,176 | 23.78% | 32.43% | +8.65 | +7.00 to +10.32 |

The gain held on longer combinations. On the longest lines the blend missed the first move 29.65% of the time and started correctly but failed later on 37.93%. This test measures repeated tactical decisions with supplied replies. It cannot measure how far ahead a network plans.

### Where did the winning endings go?

Book converted 70.51% of bishop and pawn against king, up from 57.68%, and 82.36% of knight against pawn, up from 63.15%. Each group has 512 winning starts. Across the three candidate fits **724 of 3,072** wins slipped away. The first loss of the win came after a promotion 484 times. Stalemates accounted for 403 of the 724 misses and threefold repetition for 181. Those categories describe the event, while promotion records its timing. They can overlap. The [tablebase review](../training/rev2-diagnostics.md#which-long-lines-and-won-endings-fail) uses positions from the completed test games only for analysis.

### What did the teacher cost?

[Matched timing](../../benchmarks/results/v63-cost-book.json) compares archive move loss on the same 8,192 development boards at a common elapsed optimizer time. Without charging for cached labels the blend improved all three pairs by 0.058 to 0.154 nats. The 10M teacher cache took 1,804 seconds of Mac inference. Adding that entire cost to one B200 fit left no common measured interval. Charging one sixth per fit gave changes of −0.042, −0.0002 and +0.024 nats. That accounting combines different devices and assumes serial work. The strength result is for equal training visits. The practical cost advantage depends on preparing the data in advance and reusing it.
