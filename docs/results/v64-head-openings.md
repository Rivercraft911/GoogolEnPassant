# The head-count result depends on the opening set

**On the main named-theory test, twelve heads scored 49.61% against
six at 10M.** The score rose to 56.45% on balanced theory and reached
50.98% on chaotic starts. Balanced theory was the only set where the
interval excluded parity. Giving six heads 12M fresh positions narrowed
the measured lead there to 53.71%.

[Design](../training/v64-head-openings.md) · [Paired games](../../benchmarks/results/v64-head-openings.json) ·
[Training cost](v64-budget.md) · [Suite construction](../training/v64-openings.md)

## Head to head

The first two columns of scores use the same twelve-head 10M challenger.
The third compares the two six-head schedules. Each cell gives the
first player's score and a 95% interval.

| Starts | Families | Twelve vs six at 10M | Twelve at 10M vs six at 12M | Six at 12M vs six at 10M |
| --- | ---: | ---: | ---: | ---: |
| Named theory | 63 | 49.61% [45.35, 53.15] | 50.39% [46.62, 54.10] | 48.63% [45.09, 52.11] |
| Balanced theory | 48 | 56.45% [52.73, 60.31] | 53.71% [50.93, 56.42] | 50.00% [46.24, 53.24] |
| Chaotic | 128 | 50.98% [46.48, 55.47] | 47.85% [43.95, 51.76] | 52.73% [48.44, 57.03] |

The 10M challenger recorded 59 wins, 136 draws and 61 losses on named
lines. The balanced set gave 77 wins, 135 draws and 44 losses. The
players used exactly the same weights across these sets. Family counts,
selection criteria and lines all vary. The comparison cannot isolate
the effect of starting from a roughly equal position.

## Transfer against two fixed players

| Starts | Six, 10M vs L1-long | Twelve, 10M vs L1-long | Six, 12M vs L1-long | Six, 10M vs Pawn | Twelve, 10M vs Pawn | Six, 12M vs Pawn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Named theory | 33.01% | 33.40% | 35.74% | 47.46% | 51.95% | 50.39% |
| Balanced theory | 32.23% | 36.33% | 31.64% | 47.27% | 52.54% | 52.15% |
| Chaotic | 31.64% | 33.01% | 32.62% | 49.61% | 52.73% | 51.76% |

At 10M, increasing the number of heads raised point estimates against
both opponents on all three sets. Every paired interval for these six
changes includes zero. On named lines the change against L1-long was
+0.39 percentage points [−6.97, +6.82], compared with +4.30
[+0.78, +7.81] on the [320 policy openings](v64-attention.md).

At similar cost, the twelve-head player's change against L1-long was
−2.34 points on named lines, +4.69 on balanced theory and +0.39 on
chaotic starts. Each interval includes zero. The earlier +3.98 points
on the policy starts remains a result specific to that comparison.

## Scope

All 6,912 games finished. Each matchup used both colors of 128 starts
and half points for draws. We added 5,376 games and rechecked 1,536
from the original series. The 20,000 bootstrap draws keep related
openings and colors together within each set. These are development
estimates for one seed. Several comparisons share players.

Book with six heads has 982,214 weights. The twelve-head version has
997,958. All use the ordinary trainer, the 80/20 policy blend and one
greedy network call with two passes through four shared blocks. Keep
six heads as the control. The balanced result alone cannot justify
switching architectures.
