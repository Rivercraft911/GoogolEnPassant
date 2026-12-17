# What changed at 3M?

**Both half-size players are still ahead of the matched Pawn.** Echo leads CompactReply in complete puzzles. The two are close on ordinary boards and in games. Workspace remains a useful full-size benchmark. The [released 180M Pawn](https://huggingface.co/d3xvn/pawn) still leads on puzzles with 7,464 solves.

| Player | Weights | Top engine move | 2M solves | 3M solves | Harder / 3,778 | Score vs 3M Pawn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Echo | 469,142 | 45.27% | 5,125 | 5,464 | 983 | 54.82% |
| CompactReply | 469,851 | 45.23% | 5,047 | 5,166 | 949 | 55.73% |
| Pawn, legal loss | 942,057 | 44.13% | 4,467 | 4,990 | 886 | — |
| Workspace | 944,730 | 45.95% | 5,278 | 5,684 | 1,052 | — |

This extra check used four saved checkpoints at update 2,934, all with pretraining seed 701, identical board order and the same 10M schedule. We used 32,768 development boards and all 10,000 complete ChessBench lines. The harder set covers the 1600+ rating bands. These are exploratory results. The blind evaluation remains reserved for the end of training.

Each match used the [same 192 quiet openings as at 2M](at-2m.md), ten half-moves of recorded history, both colors and greedy play. The 192 endpoint families were absent from the first 3M training boards. All 768 games finished and passed replay.

- Echo scored 111 wins, 199 draws and 74 losses. Its 95% interval was 51.30–58.20%.
- CompactReply scored 122 wins, 184 draws and 78 losses. Its interval was 52.21–59.24%.

Across the same openings, Echo’s score fell 1.82 percentage points since 2M, with a paired 95% interval from −6.64 to +2.86 points. That leaves the direction of the change uncertain. All match intervals resample entire opening pairs 20,000 times. They exclude pretraining variation.

## Half-size follow-up

At 5M, Echo reached 46.70% engine agreement, 5,754 full puzzles and 1,090 harder puzzles. CompactReply reached 46.48% engine agreement, 5,776 full puzzles and 1,092 harder puzzles. These are the first two 5M scores. The table above uses 3M so every player has the same training budget. At 5M, CompactReply alone solved 760 lines and Echo alone solved 738. Keep both candidates in the seed comparison.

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

[EchoWorkspace](../models/echo-workspace.md) keeps Echo’s four shared blocks and two passes. It spends one read on each move and lets eight slots share two updates for the whole board. It fits in 470,494 parameters. Its first run matches seed 701’s board order. Seeds 702 and 703 each repeat Pawn, Echo and CompactReply. The seed changes initialization and shuffle order together. All seven new runs pause at 2M for comparison, preserving the original optimizer schedule.

All seven passed the 65,536-position checkpoint and reload checks. On the first 4,096 development boards the hybrid matched 1,017 engine moves at this point, versus 1,007 for Echo and 1,015 for CompactReply with seed 701. This is only step 64 of 500 warmup steps. The first full check follows.

At 500,000 positions, EchoWorkspace matched 12,756 of 32,768 engine moves (38.93%), solved 4,018 complete puzzles and solved 594 harder puzzles. Echo reached 38.85%, 3,817 and 605 on the same schedule. The hybrid solved 925 lines that Echo missed and missed 724 that Echo solved. This first comparison used seed 701 and ended 11 updates before warmup finished.

```sh
gep-scale --data "$DATA" --out "$NEW_HYBRID" --seed 701 --arms echo-workspace \
  --shards 20 --through-shard 4 --batch 1024 --warmup 500 --puzzles "$PUZZLES" --reference "$REFERENCE"
for seed in 702 703
do
  gep-scale --data "$DATA" --out "$NEW_RUNS/$seed" --seed "$seed" --arms pawn echo compact-reply \
    --shards 20 --through-shard 4 --batch 1024 --warmup 500 --puzzles "$PUZZLES" --reference "$REFERENCE"
done
```

The local runner interleaves these commands at saved checkpoints. Keep each output directory separate. The [measurements](../../benchmarks/results/v9-3m.json) include checkpoint hashes, paired comparisons, puzzle transitions and the [multi-opponent experiment](outcome-pilot.md), which started from the earlier 2M weights.

[Back to results](../README.md#results)
