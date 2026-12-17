# Two small challengers at five million boards

Echo and CompactReply each beat our matched Pawn on the public puzzle set. Their order changed between 3M and 5M, and the current gap is small enough to keep both in contention. [Aggregate results and checkpoint hashes](../../benchmarks/results/v14-local.json)

| Player | Parameters | Solved at 3M | Solved at 5M | 1600+ at 5M | 2000+ at 5M |
| --- | ---: | ---: | ---: | ---: | ---: |
| CompactReply | 469,851 | 5,166 | 5,776 | 1,092 | 323 |
| Echo | 469,142 | 5,464 | 5,754 | 1,090 | 303 |
| Matched Pawn | 942,057 | 4,990 | 5,467 | 996 | 295 |
| Available lines | | 10,000 | 10,000 | 3,778 | 1,855 |

Seed 701, same ten shuffled shards, 4,890 updates, batch 1,024, Muon and AdamW on the same 10M schedule. Each solver must complete the line, allowing alternative final mates. Matched Pawn uses the legal-move loss. [Released Pawn](https://github.com/d3xvn/pawn) trained on 180M positions and solved 7,464.

CompactReply solved 760 lines Echo missed. Echo solved 738 that CompactReply missed. Resampling whole puzzles in pairs gives a 95% interval of −54 to +98 for CompactReply’s 22-line lead. Against matched Pawn, the intervals are +224 to +395 for CompactReply and +201 to +373 for Echo. The intervals condition on these checkpoints and can be narrow when puzzles are related. At 2000+ all three intervals include zero. The same holds on the 2,536 lines missed by released Pawn.

## General chess

On 32,768 ordinary development boards, Echo matched the engine on 46.70%, CompactReply on 46.48% and matched Pawn on 46.25%. Echo and CompactReply picked different moves on 8,338 boards. Their agreement gap of 0.23 percentage points has a paired standard error of 0.20 points.

| First player vs second | Wins | Draws | Losses | Score | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Echo vs matched Pawn | 99 | 218 | 67 | 54.17% | 50.91–57.55% |
| CompactReply vs matched Pawn | 118 | 179 | 87 | 54.04% | 50.39–57.55% |
| Echo vs CompactReply | 105 | 183 | 96 | 51.17% | 47.53–54.95% |

All 1,152 games passed replay verification. A win earns one point and a draw earns half a point. Each pairing switched colors on the same 192 openings, with whole opening pairs resampled for each interval. We excluded opening endpoints in the earlier 3M match and the first 5M training boards. Histories can share moves. A single training seed limits the conclusion. [All three match summaries](../../benchmarks/results/v15-speed.json)

## Which read matters?

At 1M, ordinary move agreement across seeds 701, 702 and 703 averaged 41.85% for EchoWorkspace, 41.78% for Echo, 41.72% for CompactReply and 39.72% for matched Pawn. All four used the same 32,768 development boards. On 1,940 close decisions, EchoWorkspace and Echo differed on a third of their choices. Only six of the 324 positions gained over Echo on any seed repeated across all three.

At 2M on seed 701 we froze [EchoWorkspace](../models/echo-workspace.md) and changed only the readout. It still runs the four board blocks twice. [Run the comparison](../../benchmarks/evaluation/workspace_reads.py) with `--weights`, `--dev`, `--puzzles` and an unused `--out` JSON path.

| Frozen readout | Engine hits / 32,768 | Lines / 10,000 | 1600+ / 3,778 |
| --- | ---: | ---: | ---: |
| Two workspace updates and move read | 14,538 | 4,812 | 815 |
| One workspace update and move read | 14,526 | 4,864 | 814 |
| Move read alone | 14,517 | 4,770 | 818 |
| Workspace alone | 14,085 | 4,801 | 791 |
| Direct score alone | 14,008 | 4,675 | 762 |

The move read matters more for ordinary decisions. A second workspace update gained 12 ordinary hits and lost 52 complete lines. Separately trained Echo and CompactReply solved 5,125 and 5,047 lines at this budget.

**EchoSingle** tests whether learning one move read from the start changes that trade-off. It keeps both board passes and drops Echo’s four slots and exchange matrix, leaving 467,862 parameters. Its initial predictions match one-read Echo. The three-seed comparison uses the same schedule up to 2M. Review complete lines, 1600+ lines, direct games and ordinary agreement together before choosing a player to scale. The blind test stays out of model selection.

## Faster repeat runs

Pass `--prepared-cache TENSORS PINS` to `gep-scale` to reuse verified training inputs across seeds. Use two separate directories on the SSD. Keep the pin directory private and outside the tensor directory. The original archive and its checksum are still required. The first load validates and packs the data. Later loads verify the archive and the pinned cache. No evaluation split is cached.

On one 500k shard under concurrent local load, median input preparation including source hashing took 13.08 seconds normally and 1.17 seconds with the prototype cache over three trials per path. The integrated loader reproduced all six tensors and 15 shuffled batches exactly. Its additional files cost about 128 MB per shard. Use caching for repeated runs.

A separate change that delayed reading training losses measured gains of 1.9%, 1.7% and 21.3% on three short paired blocks. Duplicate controls differed by 4–6%. The trainer keeps the existing synchronization schedule pending a longer isolated test.

[Back to results](../README.md#results)
