# V61. Which training change helps Blunder?

**At one million training positions, changing the labels helped more than changing the network.** A 469,142-weight Echo trained on L1-long's policy scored 65.53% against the same design trained on archive labels. It scored only 12.01% against L1-long itself. These are development games.

[First 5M results](rev2-first-seed.md) · [Trial design](../training/rev2.md) · [Measurements](../../benchmarks/results/v61-development.json) · [Opening suites](../datasets/opening-suites.md) · [Learning from results](rev2-consequences.md)

## Where the information came from

The archive gave scores for **2.12 of 30.19 legal moves** per board on average. On 55.05% of boards it scored only one move. The original policy target gave each missing move zero probability. A missing score need not mean a bad move. L1-long put 46.01% of its probability on those alternatives and chose one of them 31.07% of the time.

We used three targets. All three trained the value head on the best recorded archive score. The policy always normalized over legal moves when playing.

| Target for the policy | Mean move loss ↓ | Public lines / 10,000 | Converted / 256 | Score vs L1-long |
| --- | ---: | ---: | ---: | ---: |
| Original archive | 1.9052 | 4,845.5 | 122.5 | 8.89% |
| 80% L1-long, 20% archive | 1.7858 | 5,572 | 150.5 | 11.52% |
| 100% L1-long | 1.7758 | 5,633.5 | 143.5 | 12.01% |

Means over seeds 6111 and 6112. All used the release schedule, batch 512 and 256 warmup updates. Move loss is cross-entropy in nats against archive labels on 8,192 V59 development boards. The public puzzle lines and 256 winning starts from V60 are familiar. Both seeds used the same starts. Every player saved every one of the 256 drawn starts.

Both L1 recipes use **policy distillation**. The 100% row still uses archive values. L1-long contributes no weights or calls during play. These games show a head start on archive training. Beating the teacher requires separate evidence.

## Games on the development openings

Each comparison used both colors of 128 opening histories at both seeds. The 95% intervals resample whole openings after averaging colors and seeds. The same openings recur in these comparisons.

| Candidate vs control | Wins | Draws | Losses | Points | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blend vs archive | 210 | 239 | 63 | 64.36% | 61.52–67.09% |
| L1 policy vs archive | 217 | 237 | 58 | 65.53% | 62.60–68.46% |
| L1 policy vs blend | 148 | 252 | 112 | 53.52% | 50.68–56.35% |
| Scrambled blend vs blend | 58 | 253 | 201 | 36.04% | 33.01–39.16% |

The last row changes only **which unscored move gets which teacher probability**. It preserves the teacher's total mass on unscored moves and the target entropy. Loss increased by 0.2984 nats. Simply spreading probability over more moves misses much of the benefit. A separate rule that let the archive redistribute only the probability already assigned to scored moves scored 46.88% against the blend.

The blend scored 63.87% on random openings and 64.84% on openings sampled from the original Blunder. Both groups included lopsided positions. The [three additional suites](../datasets/opening-suites.md) address that limitation. We also recomputed all 19,826 post-opening moves of the first blend vs archive pair individually. Every choice matched the batched games.

## What about architecture?

All these comparisons used the 80/20 blend. The 1M release-schedule tests used the same two seeds and opening pairs. Scores are against plain two-pass Echo.

| Change | Weights | Score | 95% interval | Loss change |
| --- | ---: | ---: | ---: | ---: |
| Centered move comparisons | 469,398 | 49.80% | 46.58–52.93% | −0.00224 |
| First-pass move feedback to the board | 470,422 | 50.98% | 47.75–54.20% | −0.00048 |
| Lookup of opposite visible pieces | 469,718 | 48.44% | 45.41–51.46% | −0.00332 |
| Perpendicular lookup control | 469,718 | 49.90% | 46.88–52.93% | +0.00156 |

The opposite-piece table improved loss by 0.01375 nats over plain Echo on three 65,536-position trials. At 1M, removing the trained table changed 601 and 424 decisions on the development boards. The table influenced the policy, but its game score did not justify advancing. A learned attention logit missed the earlier loss threshold and trailed a fixed logit.

With batch 128 and 32 warmup updates, a third shared pass scored 49.51%. In a separate CPU timing on 384 boards, its median decision took 4.36 ms versus 3.20 ms for the blend. This includes board encoding. Timing varies with background work. The two-pass network advances to the 5M comparison.

## Why the controls matter

The 250K pilot favored the blend by a misleading margin. It scored 88.09% while the archive player's value predictions barely varied. Changing only the archive warmup from 32 to 256 updates raised the standard deviation of its development value logits from 0.00022 to 0.988 and lowered its move loss from 2.5010 to 2.0901. The value head does not choose the moves. This check exposes a training problem without assigning the game result to that head.

Mean optimizer time at 1M was about 231 seconds for archive training and 227 seconds for the L1 policy. Generating the teacher labels cost another 177 seconds. All students could reuse those labels. Reusing a cache changes the economics considerably. A single new student costs about 404 seconds before data handling and evaluation.
