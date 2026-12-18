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

The archive has no move histories. The adapter matched 64 of 64 top moves from Lc0's native policy mode with histories, and 64 of 64 with normalized FENs. Across 10M archive boards, every one of 297,625,207 legal slots mapped uniquely within its board. Those boards included 792,137 with legal castling and 17,270 with en passant.

## Next decision

Compare BT4 and L1-long using the same 80% teacher mix, data, optimizer, seeds and hardware for 5M positions. Keep the remaining 20% and the value target from the archive. Compare both colors against one another and a fixed opponent unrelated to either teacher. Keep the 10M expansion conditional on transfer. Make no claim of a student win from this panel.

[Aggregate and input hashes](../../benchmarks/results/v63-teacher.json) · [Adapter](../../benchmarks/data/rev2_bt4.py) · [Judge](../../benchmarks/evaluation/rev2_teacher.py) · [Recheck](../../benchmarks/evaluation/rev2_teacher_audit.py)

Reproduce the original comparison with the [teacher procedure](../training/rev2-teacher.md). Then run the recheck from this checkout with the same environment.

```sh
"$P" -B -m benchmarks.evaluation.rev2_teacher_audit --work "$W"
```
