# What changed at 3M?

**At 3M, Echo solved 474 more puzzles than matched Pawn and CompactReply solved 176 more.** The [released 180M Pawn](https://huggingface.co/d3xvn/pawn) led all four players with 7,464 solves.

| Player | Weights | Top engine move | 2M solves | 3M solves | Harder / 3,778 | Score vs 3M Pawn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Echo | 469,142 | 45.27% | 5,125 | 5,464 | 983 | 54.82% |
| CompactReply | 469,851 | 45.23% | 5,047 | 5,166 | 949 | 55.73% |
| Pawn, legal loss | 942,057 | 44.13% | 4,467 | 4,990 | 886 | — |
| Workspace | 944,730 | 45.95% | 5,278 | 5,684 | 1,052 | — |

This extra check used four saved checkpoints at update 2,934, all with pretraining seed 701, identical board order and the same 10M schedule. We used 32,768 development boards and all 10,000 complete ChessBench lines. The harder set covers the 1600+ rating bands. This exploratory check left the blind split closed.

Each match used the [same 192 quiet openings as at 2M](at-2m.md), ten half-moves of recorded history, both colors and greedy play. The 192 endpoint families were absent from the first 3M training boards. All 768 games finished and passed replay.

- Echo scored 111 wins, 199 draws and 74 losses. Its 95% interval was 51.30–58.20%.
- CompactReply scored 122 wins, 184 draws and 78 losses. Its interval was 52.21–59.24%.

Across the same openings, Echo’s score fell 1.82 percentage points since 2M, with a paired 95% interval from −6.64 to +2.86 points. That leaves the direction of the change uncertain. All match intervals resample entire opening pairs 20,000 times. They exclude pretraining variation.

## Half-size follow-up

[At 5M](at-5m.md), CompactReply solved 5,776 lines to Echo’s 5,754. The players still disagreed on 1,498 solutions. CompactReply alone solved 760 and Echo alone solved 738.

## Where Pawn caught up

Echo led by 1,169 puzzles at 1M, 658 at 2M and 474 at 3M. The source of the change shifted.

| Contribution to Pawn closing the gap | 1M to 2M | 2M to 3M |
| --- | ---: | ---: |
| Mate in one | 264 | −7 |
| All longer solutions | 247 | 191 |
| **Total** | **511** | **184** |

At 1M, Pawn still missed 907 mates in one. Echo missed 486. By 2M, each had learned about 64% of its own misses. Pawn had 421 more opportunities to gain. This explains a large part of the early narrowing without assuming twice the weights produced faster learning.

From 2M to 3M, lines requiring exactly two decisions from the solver contributed 135 of the 184. Longer lines contributed another 56. On the 4,296 puzzles both had missed at 2M, Echo solved 789 at 3M and Pawn solved 703. Echo continued to find more new solutions on that common set.

On harder puzzles, Pawn gained 407 and lost 246. Echo gained 405 and lost 282. Echo had more earlier solves at risk. Its fraction lost was slightly lower (32.8% vs 33.9%). The data locate the changing gap. They cannot isolate a causal effect of parameter count. Reuse these public puzzles for evaluation only.

## What is training next?

The follow-up tested [EchoWorkspace](../models/echo-workspace.md), a 470,494-parameter player with Echo’s four shared blocks, one read per move and two updates to eight shared slots. At 500,000 positions on seed 701 it solved 4,018 lines, against Echo’s 3,817. On harder puzzles it trailed 594 to 605. [V10](../../benchmarks/results/early-studies.json) later removed the workspace from the frozen model and lost 30 solves.

The [three-seed comparison](at-5m.md#which-read-matters) measured ordinary moves at 1M. The commands below show the original schedules through 2M. Use a separate directory per run.

```sh
gep-scale --data "$DATA" --out "$NEW_HYBRID" --seed 701 --arms echo-workspace \
  --shards 20 --through-shard 4 --batch 1024 --warmup 500 --puzzles "$PUZZLES" --reference "$REFERENCE"
for seed in 702 703
do
  gep-scale --data "$DATA" --out "$NEW_RUNS/$seed" --seed "$seed" --arms pawn echo compact-reply \
    --shards 20 --through-shard 4 --batch 1024 --warmup 500 --puzzles "$PUZZLES" --reference "$REFERENCE"
done
```

The [3M measurements](../../benchmarks/results/v9-3m.json) include checkpoint hashes, paired comparisons, puzzle transitions and the [multi-opponent experiment](outcome-pilot.md), which started from the earlier 2M weights.

[Back to results](../README.md#results)
