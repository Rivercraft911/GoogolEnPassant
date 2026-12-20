# Can replay preserve bishop endings?

**Queen-only replay had the highest average on all three winning tests.**
Replaying moves with a bishop present recovered most of the conversion
loss from the [original update](v64-queen.md). It missed the planned
two-point improvement and fell slightly behind queen-only replay. We
found no advantage specific to including the bishop.

[Design and reproduction](../training/v64-retention.md) ·
[Paired results and checks](../../benchmarks/results/v64-retention.json)

## Matched updates

We started from two 10M Book players, seeds 6221 and 6222. Each has
982,214 weights, uses two shared passes and makes one greedy choice per
turn. Both replay versions kept the original 512 queen lessons in each
round. In each batch of 32, we replaced two of the 28 ordinary positions
with successful post-promotion decisions by the original parent. This
substitution changed 512 of the 8,192 examples over two rounds.

The original players won 1,597 and 1,643 of their 2,048 demonstration
games, respectively. Each supplied 512 moves per material type, one per
won game on distinct placement families. We set aside the tests first.
The same starting positions and defenses apply to each comparison.

| Book | Guaranteed queen mates | Bishop and pawn wins converted | Pawn wins converted |
| --- | ---: | ---: | ---: |
| Before updates | 51.46% | 69.73% | 86.77% |
| Original queen update | 58.40% | 67.77% | 89.11% |
| Queen-only replay | **60.62%** | **70.61%** | **90.28%** |
| Bishop replay | 59.77% | 69.58% | 89.75% |

The queen column tests 2,048 fresh starts under **every legal defense**
using the fully solved policy. Each pawn column uses 1,024 fresh winning
starts against one Syzygy defense per start. All eight players also saved
all 256 draws with each material type. Across 20,480 pawn games, we
replayed the moves and verified the endings. Percentages average the two
parents. All comparisons use the same cases.

## Why the specific hypothesis failed

| Change versus the original update | Queen mates | Bishop and pawn wins | Pawn wins |
| --- | ---: | ---: | ---: |
| Bishop replay | +1.37 [+0.22, +2.51] | +1.81 [+0.10, +3.47] | +0.63 [−0.59, +1.81] |
| Queen-only replay | +2.22 [+1.03, +3.42] | +2.83 [+1.12, +4.49] | +1.17 [+0.05, +2.34] |

Changes are in percentage points with paired 95% intervals over starts.
Bishop replay converted 160 bishop-and-pawn wins that the original update
missed and lost 123 of its wins. Its gains were +2.05 and +1.56 points
on the two parents. The mean was below the required +2.00 points. The
change against queen-only replay was −1.03 [−2.69, +0.59]. All five
retention checks passed, including bishop-and-pawn conversion against
the unmodified parent at −0.15 [−1.81, +1.46].

The two types of replay affected different failures. On bishop-and-pawn
starts the original update lost 403 wins to stalemate and 192 to repetition
after promotion with the bishop still present. Bishop replay reduced those
stalemates to 355 while repetitions reached 195. Queen-only replay had
395 stalemates and 142 repetitions. These counts sum both seeds.

The two fitted players did not change uniformly. On the queen guarantee,
bishop replay moved −6.40 points on one seed and +9.13 on the other.
Queen-only replay moved −3.66 and +8.11. The intervals resample starts
and omit uncertainty from training another model. The higher mean for
queen-only replay is a reason to investigate how replay protects earlier
skills. It does not establish a general improvement.
