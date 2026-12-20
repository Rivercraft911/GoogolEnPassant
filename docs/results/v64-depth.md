# Does training at three passes make Book stronger?

**Keep two passes as the baseline.** The full three-pass model solved
129 more puzzles and gained against both fixed rivals on 320 openings.
It scored 45.83% against two passes on the original set and 50.08%
on the larger one. Switching late delivered nearly the same gain against
L1-long with 26% of the extra training time. Both alternatives still
require twelve block applications per move instead of eight.

[Training plan](../training/v64-depth.md) · [Initial results](../../benchmarks/results/v64-depth.json) ·
[Additional openings](../training/v64-pass-games.md) · [Extended games](../../benchmarks/results/v64-depth-games.json)

## Fitting the same 10M positions

All three students used the ordinary optimizer, a common initialization
and the same order for 19,540 updates at seed 6411. Each uses 982,214
weights and plays greedily with a single network call. Each pass
applies the same four shared blocks. The full student used three passes
from the start. The late student restored the standard two-pass
checkpoint at step 14,655 and added a third pass for the final 2.5M
positions. Both used three passes during play.

| Passes | Policy KL ↓ | Full lines / 10,000 | Won endings / 256 | Update minutes | With labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two | 0.17762 | 7,297 | 200 | 61.4 | 92.7 min |
| Three | 0.16038 | 7,426 | 202 | 86.2 | 117.5 min |
| Two then three | 0.16752 | 7,330 | 215 | 67.9 | 99.2 min |

Training at three passes reduced KL against the 80/20 target by 9.70%
on 8,192 boards. It added 1.29 points on complete lines [0.70, 1.89].
The gain in win conversion was +0.78 points [−5.08, +6.25]. The late
switch added +0.33 points on puzzles [−0.08, +0.73] and +5.86 points in
win conversion [+2.34, +9.77]. All three defended all 256 drawn endings.
The 95% intervals resample paired cases.

On the M4 Pro the extra pass added 40.45% to full training time and
10.62% with a late switch. The totals count the same 31.3 minutes of
teacher work once per player. Training both alternatives actually took
107.8 minutes of new updates, including 21.6 minutes for the late arm.
All labels came from cache.

## Direct games

| First player vs second | 96 starts in 50 families | 320 separate families |
| --- | ---: | ---: |
| Three vs two | 45.83% [41.58, 49.74] | 50.08% [47.66, 52.50] |
| Late vs two | 51.82% [47.62, 55.61] | 50.78% [48.28, 53.20] |
| Three vs late | No games | 49.53% [47.03, 52.11] |

Against standard Book on the initial set, the full model had 38 wins,
100 draws and 54 losses. Late had 49 wins, 101 draws and 42 losses.
On the larger set the full model finished just one win ahead of its
losses, with 139 wins, 363 draws and 138 losses. Neither schedule
reached the 55% match criterion. All 1,536 games on the original set
and 5,760 on the additional set finished. Each total includes reused
control games.

## The same opponents

| Player | 96 vs L1-long | 96 vs Pawn | 320 vs L1-long | 320 vs Pawn |
| --- | ---: | ---: | ---: | ---: |
| Two | 32.55% | 47.66% | 30.86% | 47.27% |
| Three | 34.11% | 54.17% | 35.63% | 51.41% |
| Late | 32.81% | 51.82% | 35.39% | 49.45% |

On the larger set, training at three passes changed the score by
+4.77 points against L1-long [+1.64, +7.97] and +4.14 against Pawn
[+0.39, +7.89]. The late switch gained +4.53 against L1-long
[+1.33, +7.73] and +2.19 against Pawn [−1.02, +5.39]. The full
player's advantage over the late player against L1-long was
+0.23 [−3.05, +3.52]. That comparison leaves room for differences in
either direction.

The [earlier inference-only test](rev2-passes.md) added an untrained
pass to a two-pass player. Here, both players practiced at the depth
they used in games. Training deeper can help against these opponents
without producing a reliable head-to-head gain against the control.

Each matchup uses both colors, draws worth half and a 320-ply cap
after the opening. Intervals use 20,000 resamples over four-ply
families. The groups contain different starts and share the same
fitted players. The [promotion criteria](../training/v64-local.md#decision)
require independent training seeds.
