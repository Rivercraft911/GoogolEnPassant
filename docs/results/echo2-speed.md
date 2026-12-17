# How fast can Echo 2 learn on the Mac?

We timed the teacher and the 469,398-weight [centered Echo 2](echo2.md) separately on an M4 Pro. Both use the same GPU. When a run needs new teacher labels, add those seconds to the training budget. A second experiment can reuse the labels.

**Full depth is the better starting point at one million positions.** An early single pass plus replay saved time and improved loss in the small pilot. In the [larger comparison](#v59-does-replay-help-at-one-million-positions), it saved 5.7% of fit time but increased loss on all three seeds.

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

## V59. Does replay help at one million positions?

**Keep full depth as the baseline.** Replay saved 13.8 seconds per fit, but its move loss rose on all three seeds. The [launch rule](../../benchmarks/reporting/echo2_gate.py) required lower mean loss and improvement on at least two seeds, with no increase in total fit time and no drop in total hits or mean engine score. We held the four-hour run.

Each pair started from identical weights and saw the same shuffled million positions. The replay player used one pass for 4,639 updates and two for the remaining 4,639. Its last 187,500 examples were random repeats without replacement. Full depth used two passes for all 7,813 updates. Both kept the short final batch. We used Muon, batch 128, a 32-update warmup and decay over the final quarter. The replay player trained first for seed 5902 and second for seeds 5901 and 5903. Both players used two passes for evaluation.

| Seed | Seconds, full / replay | Move loss, full / replay | Hits, full / replay | Engine change / 100 |
| --- | ---: | ---: | ---: | ---: |
| 5901 | 243.4 / 230.8 | 1.7893 / 1.8113 | 3,809 / 3,704 | -0.228 |
| 5902 | 240.8 / 227.3 | 1.7847 / 1.7914 | 3,772 / 3,806 | +0.100 |
| 5903 | 239.0 / 223.8 | 1.7690 / 1.7772 | 3,813 / 3,808 | -0.036 |

The [comparison](../../benchmarks/results/v59-million.json) uses 8,192 new positions outside the 61M training pool by piece placement, including mirrored and color-swapped boards. The archive lacks game histories. We normalized clocks for Stockfish 19 and scored every chosen move at 4,096 nodes, including moves absent from the archive labels. Differences below are replay minus full depth. The 95% intervals resample boards after averaging the matched seeds.

- Move loss increased by 0.0123 nats (+0.0071 to +0.0175).
- Top recorded move agreement fell from 46.36% to 46.05%, a change of −0.31 percentage points (−0.75 to +0.15).
- Engine score changed by −0.055 expected points per 100 (−0.203 to +0.096). This leaves the direction of the engine effect uncertain.

In a separate match, replay won 94, drew 170 and lost 120 games. That gave it **46.6% of the points** (95% interval 43.2% to 50.0%). We played both colors on 64 public openings per seed, using the highest-scoring legal move with no search. No game reached the 240-ply cap. We resampled openings with both colors and all seeds together. The match was exploratory and did not affect the launch rule.

A follow-up check sampled 4,096 repeated and 4,096 other training positions per seed. We compared the final players on the exact same rows within each pair. On the repeated boards, replay reduced loss against the mixed training targets by 0.0105 on average. On the other boards, loss rose by 0.0183. The benefit appears concentrated on the examples seen twice.

Labeling the million positions took 176.7 seconds once. The policy targets mixed 80% L1-long probabilities with 20% archive probabilities. On a fresh million, including label time cuts the time savings from 5.7% to 3.3%. Training time includes the depth switch and excludes routine checkpoints and grading. This experiment changed depth, repeat visits and the decay horizon together. A useful follow-up would change only the length of the shallow phase and keep every training row and update fixed.

## Reproduce the schedules

The [speed experiment](../../benchmarks/training/echo2_speed.py) accepts the same mixed training and archive development files as the [Echo 2 pilot](echo2.md#reproduce-the-pilot). Use fresh directories on the SSD. For V59, supply the million-row mixed training file and the separate 8,192-row panel. The commands train and export predictions. The Stockfish and game evaluations run separately.

```sh
python -m benchmarks.training.echo2_speed --train "$TRAIN" --dev "$DEV" --out "$RUNS/v56"
python -m benchmarks.training.echo2_speed --train "$TRAIN" --dev "$DEV" --out "$RUNS/v58" --replay
python -m benchmarks.training.echo2_speed --train "$TRAIN_1M" --dev "$DEV_59" --out "$RUNS/v59" --replay --seeds 5901 5902 5903
```
