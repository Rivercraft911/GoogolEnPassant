# BT4 passed the move comparison

The [original decision rule](../training/rev2-teacher.md) allows a matched student trial. The result measures expected points according to Stockfish. It does not estimate a win rate, Elo, or how much of the advantage a small model can learn.

On 2,048 fresh Blunder self-play games, one decision per game, BT4 and L1-long chose different moves 715 times (34.9%). With just the fields available in training, BT4 gained 0.48 percentage points across all positions and 1.37 points where they disagreed. Stockfish judged BT4 better on 108, worse on 62, and equal on the rest. Both policies used one evaluation. Only the offline judge searched.

| Input and judge | Mean change vs L1 | 95% interval | ≤12 pieces | More pieces |
| --- | ---: | ---: | ---: | ---: |
| Archive fields, 4,096 nodes | +0.478 | +0.233 to +0.740 | +0.114 | +0.842 |
| Full history, 4,096 nodes | +0.524 | +0.279 to +0.790 | +0.161 | +0.886 |
| Archive fields, 16,384 nodes | +0.473 | +0.220 to +0.751 | +0.034 | +0.912 |
| Full history, 16,384 nodes | +0.531 | +0.272 to +0.814 | +0.081 | +0.980 |

All changes are percentage points. Each material group has 1,024 games. Intervals use the paired bootstrap within groups. The second budget rechecked all 747 games with at least two distinct choices among the three policies. Shared decisions always contribute zero. It tests judge sensitivity on the same sample. There is little evidence for a late-game improvement. History changed 95 BT4 decisions.

The full FP32 BT4 graph has about 185M weights. Summing its floating-point initializers gives 185,254,099 elements, including constants and the auxiliary output heads. L1-long has 981,889 parameters. Only policy probabilities transfer to the students.

The archive has no move histories. The adapter matched 64 of 64 top moves from Lc0's native policy mode with histories, and 64 of 64 with normalized FENs. Across 10M archive boards, every one of 297,625,207 legal slots mapped uniquely within its board. Those boards included 792,137 with legal castling and 17,270 with en passant.

## First five million labels

The H100 returned ten verified 500,000-board files. Every legal probability array passed its source, shape, normalization and masking checks. The two teachers disagreed on 1,776,025 boards. The archive scored both choices in 401,444 disagreements. It rated BT4 higher on 215,770, lower on 115,916 and equal on 69,758. The mean advantage in this selected subset was 2.14 percentage points. Only 22.6% of disagreements had both archive scores, so this comparison cannot estimate the difference across all boards.

| On the same 5M boards | L1-long | BT4 |
| --- | ---: | ---: |
| Favorite lacked an archive score | 32.13% | 25.99% |
| Probability assigned to unscored moves | 47.16% | 42.90% |
| Mean probability of the favorite | 50.44% | 53.91% |
| Mean policy entropy, nats | 1.448 | 1.509 |
| Favorite scored over 10 points below the archive best, out of 5M | 43,148 | 19,133 |

The counts of large errors are lower bounds. Unknown scores remain unknown. See the [measurement code](../../benchmarks/reporting/rev2_teacher_support.py), [counts and sums](../../benchmarks/results/v63-teacher-support.json) and [trial order](../training/rev2-live.md).

## Student results

The matched [student trial](rev2-transfer.md) favored L1-long at 5M positions. Keep the original decision rule below for reproduction.

See the [paired student studies and pilot](../training/rev2-hybrid.md) for the schedule and controls.

Compare BT4 and L1-long using the same 80% teacher mix, data, optimizer, seeds and hardware for 5M positions. Keep the remaining 20% and the value target from the archive. Compare both colors against one another and a fixed opponent unrelated to either teacher. Keep the 10M expansion conditional on transfer. Make no claim of a student win from this panel.

[Aggregate and input hashes](../../benchmarks/results/v63-teacher.json) · [Adapter](../../benchmarks/data/rev2_bt4.py) · [Judge](../../benchmarks/evaluation/rev2_teacher.py) · [Recheck](../../benchmarks/evaluation/rev2_teacher_audit.py)

Reproduce the original comparison with the [teacher procedure](../training/rev2-teacher.md). Then run the recheck from this checkout with the same environment.

```sh
"$P" -B -m benchmarks.evaluation.rev2_teacher_audit --work "$W"
```
