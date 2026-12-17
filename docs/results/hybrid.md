# Can a deeper Echo learn from L1-long?

We tested three ideas separately. A teacher can give probabilities for every legal move. A narrow model can afford more layers. A second residual stream can carry some of what earlier layers learned. The important question is which combination helps a small player on new boards.

## V27. Two finalists

At one million positions, we [evaluated five small designs](../../benchmarks/results/v27-screen.json) with three initialization seeds and one shared board order. Each model scored 8,192 ordinary boards. Stockfish also evaluated its choices on 1,024 fixed positions at 4,096 nodes per move. Public puzzles played no part in selecting the finalists.

| Design | Weights | Dev loss ↓ | Engine points / 100 | Complete / 10,000 | Hard / 3,778 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Streams | 469,162 | 1.9778 | 47.69 | 4,870.3 | 822.0 |
| Echo | 469,142 | 1.9814 | 47.38 | 4,841.7 | 809.7 |
| Staged | 469,142 | 1.9949 | 47.18 | 4,850.7 | 814.0 |
| Hinge | 469,238 | 2.0038 | 47.30 | 4,764.0 | 771.7 |
| Once | 469,142 | 2.0185 | 47.13 | 4,677.7 | 760.7 |

Streams led. Its engine advantage over Echo was 0.31 points per 100, with a paired 95% interval from −0.18 to +0.81. Echo trained faster. Both met the [selection rule](../training/model-family.md) and advanced to 5M. Local Pawn solved 4,026 puzzles at 1M on a single seed. [Released Pawn](sub-million.md) solved 7,464 after 180M positions.

### Why Echo earned the 61M run

At 5M positions per seed, **Echo trained 5.46% faster**. Streams still led on move loss and expected points. Both stayed within the [selection thresholds](../training/model-family.md#selection-protocol), so throughput decided which design to scale.

| Design | Weights | Dev loss ↓ | Engine points / 100 | Training boards / second |
| --- | ---: | ---: | ---: | ---: |
| Echo | 469,142 | 1.82594 | 49.13 | 4,698 |
| Streams | 469,162 | 1.82009 | 49.40 | 4,455 |

The [5M comparison](../../benchmarks/results/v27-selection.json) used seeds 2701 and 2702. Streams gained 0.26 expected points per 100 over Echo. Its paired 95% interval ran from −0.23 to +0.75, including zero. We resampled 1,024 boards after averaging both seeds. The intervals describe these checkpoints on the development panel.

Local Pawn ran on seed 2701 only. On that seed Echo gained 0.43 points per 100 over local Pawn (−0.41 to +1.28) and Streams gained 0.57 (−0.19 to +1.34). Neither lead was clear. These are engine estimates for individual moves. Games, puzzles and comparisons with released Pawn are separate tests.

Blunder continues from Echo’s 2701 checkpoint. Book and Holy Hell use wider versions of the same design with new weights.

## V36. Change the teacher

[L1-long’s training log](https://github.com/KilroyHere/chess-nn/blob/main/experiments/goal150/LEDGER.md) describes mixing predictions from a 4M teacher with engine targets. Our experiment borrows the 80/20 ratio. The released L1-long student is our teacher.

We froze the 1M Echo and Streams players from seed 2701. We trained a small adjustment to the output of the second pass on 8,192 previously seen training boards. Each update trained 1,736 weights. The archive control used only the recorded engine scores. The blend used 80% L1-long legal-move probabilities and 20% archive probabilities. Both updates saw the same three orders.

| Student | Target | Weights | Dev loss ↓ | Best archive move | Complete / 10,000 | Hard / 3,778 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Echo | Unchanged | 469,142 | 1.9807 | 40.55% | 4,892 | 826 |
| Echo | Archive | 470,878 | 1.9697 | 41.00% | 4,747.7 | 794 |
| Echo | Blend | 470,878 | 1.9602 | 41.04% | 4,768.3 | 806 |
| Streams | Unchanged | 469,162 | 1.9737 | 40.70% | 4,866 | 817 |
| Streams | Archive | 470,898 | 1.9617 | 40.89% | 4,704.3 | 793.7 |
| Streams | Blend | 470,898 | 1.9517 | 41.31% | 4,758 | 812 |

**The blend helped both updates, but the original players still solved more puzzles.** The mix improved Streams by 53.7 solves against its archive control and lost 108 against the unchanged checkpoint. Compared with Echo, Streams gained just 0.00064 more nats from the teacher. The paired interval for the difference in loss changes spans −0.00265 to +0.00126. We have little evidence that the teacher specifically needs Streams.

[All V36 measurements](../../benchmarks/results/v36-teacher.json) use the same 8,192 development boards. The intervals resample boards after averaging training orders. They omit variation across starting checkpoints. The public puzzle test was exploratory.

## V37. Spend fewer weights on each layer

Our [deep Echo prototype](../../benchmarks/models/deep_echo.py) keeps the two reads per move and four shared memory slots. Following L1-long’s depth experiment, it uses 14 narrow layers. Each square’s attention depends on where another square lies and whether a piece blocks the path. The layers share the table of relative positions.

The optional trace retains a fraction of earlier changes to each square. It uses 38 learned coefficients. [DeepSeek’s mHC](https://arxiv.org/abs/2512.24880) inspired the use of multiple residual streams. This experiment omits the dynamic mixing and matrix projection in that paper.

| Player | Blocks × passes | Width | Weights | One board | Batch of 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Echo | 4 × 2 | 96 | 469,142 | 2.57 ms | 46.35 ms |
| Deep Echo | 14 × 1 | 56 | 462,265 | 2.51 ms | 45.47 ms |
| Deep Echo with trace | 14 × 1 | 56 | 462,303 | 2.85 ms | 45.32 ms |

[CPU measurements](../../benchmarks/results/v37-costs.json) use FP32 on an M4 Pro. Single-board medians cover 32 different boards. Batch times measure all 32 together. At 32 legal moves the narrow design needs about 36% fewer dense multiply-accumulates than Echo. That estimate excludes elementwise operations. The timings show why a cheaper arithmetic count can still cost more on a single board.

## V38. Combine the ideas from the first update

We trained six players from scratch. Each saw the same 8,192 training boards, then a different set of 8,192 development boards. Within each pair the starting weights and board order were identical. The players used 256 Adam steps at 0.0005 with 32 boards per step. Each trained its value predictions on the same archive scores.

| Design | Weights | Archive loss ↓ | Blend loss ↓ | Archive hits | Blend hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Echo | 469,142 | 2.9586 | **2.8708** | 1,735 | **1,834** |
| Deep Echo | 462,265 | 2.9469 | 2.8965 | 1,760 | 1,781 |
| Deep Echo with trace | 462,303 | 2.9469 | 2.8969 | 1,762 | 1,778 |

A hit means the player picked a move tied for best in the archive. Moves missing from the archive count as misses. Loss measures how much probability went to the recorded moves. Lower is better.

**Echo with the teacher had the best early result.** Relative to archive-only Echo, the blend lowered loss by 0.0878 nats and gained 99 hits. The paired 95% interval for that hit-rate gain was +0.42 to +2.00 percentage points. Relative to Echo with the same teacher, the full hybrid lost 56 hits and increased loss by 0.0261 nats, with a paired interval of +0.0148 to +0.0379.

The two narrow models were close. Adding memory to the narrow model with the blend cost three hits. A [separate diagnostic](../../benchmarks/results/v38-trace.json) disabled the trace after training. It changed five choices and left the total hit count unchanged.

The [six-run record](../../benchmarks/results/v38-hybrid.json) covers one seed. Its intervals resample development boards and omit retraining variation. This pilot measured early move prediction. It cannot tell us which player will lead on puzzles or in games after millions of examples. V39 repeats the teacher comparison on Echo with more boards and three matched seeds.

## V39. Does the teacher still help on eight times the data?

**Yes, in early training.** All three 469,142-weight Echo pairs improved on a familiar set of 8,192 development boards. Each pair used identical initialization and order, one pass over 65,536 positions and 2,048 Adam updates. Training placements exclude V38 training, development boards and public puzzle decisions under file reflection and color reversal. Only the policy targets changed. The blend used 80% L1-long probabilities and 20% archive probabilities.

| Seed | Archive loss | Blend loss | Archive hits | Blend hits | Extra hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3901 | 2.7334 | 2.6931 | 2,109 | 2,112 | 3 |
| 3902 | 2.7268 | 2.6476 | 2,080 | 2,237 | 157 |
| 3903 | 2.7272 | 2.6549 | 2,067 | 2,133 | 66 |

The [six-run replication](../../benchmarks/results/v39-replication.json) cleared the thresholds set before training. Mean move loss fell by **0.0640 nats** (95% interval 0.0578 to 0.0703) and agreement with a best archived move rose by **0.92 percentage points** (+0.48 to +1.36). We averaged paired differences across seeds on each board before 5,000 bootstrap draws. These intervals describe variation across boards for the six players. The three gains in hits show how much the training seed can matter.

The [independent move grading](teachers.md) asks whether this gain also shows up when the archive never scored a player's choice. These small tests measure early learning. They leave puzzle strength, full games and the long training recipe open.
