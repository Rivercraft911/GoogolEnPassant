# How fast can Echo 2 learn on the Mac?

We timed the teacher and the 469,398-weight [centered Echo 2](echo2.md) separately on an M4 Pro. Both use the same GPU. When a run needs new teacher labels, add those seconds to the training budget. A second experiment can reuse the labels.

**The most promising schedule starts shallow, restores full depth halfway through and revisits 18.75% of the boards.** Across three fresh seeds, this gave lower move loss in less time. We still need a larger test to tell if it plays stronger chess.

## V55. Cache the teacher once

With batches of 64, the [compiled teacher](../../benchmarks/data/teacher_cache.py) generated L1-long probabilities for 65,536 boards in **11.55 seconds**, including the final local write. The older low-priority CPU run took 161.34 seconds under different load. All top moves agreed. The largest absolute change in a legal move probability was 0.00000382.

We repeated CPU and GPU labeling in both orders on two blocks of 4,096 boards, after warmup. The previous CPU code averaged 479 boards/s and the GPU path averaged 5,662 boards/s, an **11.8× speedup**. This includes gathering the legal moves. The GPU path also checks the input arrays. The [measurements](../../benchmarks/results/v55-teacher.json) cover local inference with the existing FP32 teacher weights.

## V56. Spend fewer updates at full depth

Each run used the same 65,536 boards once. The staged model ran the four shared blocks once for the first half of training and twice thereafter. It restored every optimizer buffer at the switch. Both players used two passes at evaluation. We timed updates, compilation and the switch. We excluded data loading, teacher preparation, grading and final export.

| Board passes | Batch | Seconds | Boards/s | Move loss ↓ | Hits / 8,192 | Engine / 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two | 128 | 16.59 | 3,951 | 2.2323 | 2,870 | 43.69 |
| One then two | 128 | 12.81 | 5,115 | 2.2201 | 2,865 | 43.45 |
| Two | 64 | 18.14 | 3,614 | 2.4765 | 2,452.7 | 40.78 |
| One then two | 64 | 14.57 | 4,499 | 2.2552 | 2,822 | 42.96 |
| Two | 256 | 15.15 | 4,325 | 2.2719 | 2,786.3 | 42.99 |

The staged 128-board schedule **cut update time by 22.8%**. Loss fell by 0.0122 nats, but the engine difference was −0.23 points per 100 (paired 95% interval −0.78 to +0.31). It narrowly cleared the screening rule of at least 1.1× throughput, at most 0.010 more loss, at most 0.25 percentage points fewer hits and at most 0.25 fewer engine points per 100. There is still room for a real strength loss.

The [15 runs](../../benchmarks/results/v56-schedules.json) rotated execution order across seeds 5601–5603. Starting weights and board order matched within each seed. We kept the warmup at 4,096 boards and cooled down over the final quarter. All used Muon and AdamW with the same peak learning rates. The batch conclusions apply to those settings. We did not tune a separate learning rate for each size.

## V57. Can we train just 256 weights?

We copied the [61M Blunder](v27-scale.md) into Echo 2 and kept the original weights fixed. The extra comparison starts at zero. Before training, every prediction matched the parent on 8,192 new diagnostic boards. We excluded training and evaluation placements shared with the parent or protected splits, including reflections. Game ancestry remains unchecked. The source lacked clocks, so engine grading used reconstructed positions with reset clocks.

Preparing 65,536 teacher targets took 11.79 seconds. Caching the [frozen move features](../../benchmarks/training/echo2_cache.py) took another 8.86 seconds. Fitting the comparison took under half a second per run. We used Adam at 0.003 for 512 batches of 128. Each target used three shuffles of the same data and one shared parent.

The [mixed target](../../benchmarks/results/v57-frozen.json) lost seven hits on average against the unchanged parent, increased move loss by 0.00028 and changed engine points by +0.06 per 100 (−0.10 to +0.24). Archive labels alone also increased loss. We kept the parent unchanged. This test leaves open whether updating the board representation along with the comparison would help.

## V58. Use the saved time for extra practice

We kept all 65,536 boards and their labels in the same order within each pair. The staged runs then revisited 12,288 randomly chosen boards without replacement. They took 608 updates, the first 304 at one pass through the board. The control took 512 updates at two passes. Both used batches of 128. The staged schedule changes depth, cooldown timing and the number of examples together.

| Schedule | Update time | Move loss ↓ | Hits / 8,192 | Engine / 100 |
| --- | ---: | ---: | ---: | ---: |
| Two passes throughout | 15.96 s | 2.2379 | 2,846.3 | 43.19 |
| One then two, with replay | 15.05 s | 2.1909 | 2,912.7 | 43.44 |

The [six fresh runs](../../benchmarks/results/v58-replay.json) used seeds 5801–5803. Loss improved on every seed, by 0.0470 nats on average (95% interval 0.0409 to 0.0530). Agreement with a best recorded move rose by 0.81 percentage points (+0.31 to +1.30). The engine difference was +0.25 expected points per 100 (−0.33 to +0.81). Only one seed gained engine points. This met our rule for a larger trial, which required lower loss, no extra total training time and a nonnegative mean engine difference.

Across V56–58, Stockfish 19 graded unrestricted choices on 1,024 boards per study at 4,096 nodes per move. V56 and V58 used consecutive disjoint blocks of the familiar development panel. V57 used a separate split and a much more experienced parent. Each interval resamples boards 10,000 times after averaging the paired differences across seeds or shuffles. The intervals omit variation from retraining. These are short training trials. There were no games or puzzle evaluations.

## Planning a Mac run

At the measured rates, 65,536 fresh positions need roughly 12 seconds for labels and 15 seconds for staged updates with replay. Reserving 15% of wall time for loading, checkpoints, evaluation and slowdowns gives about **22M distinct positions in three hours or 30M in four**. These are projections. First check both schedules at 1M distinct positions using the same labels, a separate set of engine positions and paired games. Compare time to the same quality and keep the checkpoints separate from the released players.

The [speed experiment](../../benchmarks/training/echo2_speed.py) accepts the same mixed training and archive development files as the [Echo 2 pilot](echo2.md#reproduce-the-pilot). Use fresh directories on the SSD.

```sh
python -m benchmarks.training.echo2_speed --train "$TRAIN" --dev "$DEV" --out "$RUNS/v56"
python -m benchmarks.training.echo2_speed --train "$TRAIN" --dev "$DEV" --out "$RUNS/v58" --replay
```
