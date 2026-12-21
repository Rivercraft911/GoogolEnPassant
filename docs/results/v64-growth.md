# Starting with one pass saved time and lost puzzle solutions

**Keep two passes throughout training.** Starting with a single pass
for 6M positions cut training and label time by 18.74% at 10M.
Investing those savings in fresh positions brought the budget to 11.5M.
That player still solved 103 fewer complete lines than ordinary 10M Book.
With the extra data it scored 50.16% against standard Book over 640
games, leaving a plausible difference of a few points in either direction.

[Design](../training/v64-growth.md) · [Paired results](../../benchmarks/results/v64-growth.json) ·
[Additional games](../../benchmarks/results/v64-growth-games.json) ·
[Opening plan](../training/v64-pass-games.md)

## Cost on the M4 Pro

| Positions | Passes in training | Block applications | Labels | Student | Standalone time |
| --- | --- | ---: | ---: | ---: | ---: |
| 10M | Two throughout | 80M | 31.3 min | 61.4 min | 92.7 min |
| 10M | One then two | 56M | 31.3 min | 44.0 min | 75.3 min |
| 11.5M | One then two | 68M | 37.7 min | 53.0 min | 90.7 min |

The first 6M training visits averaged 4,971 boards per second.
Both two-pass continuations averaged about 2,788. The 11.5M version
cost 2.14% less than the ordinary player, within the planned 5%
margin. The two new fits shared those first 6M visits, including the
optimizer state. Together they used 15.5M training visits in 76.9
minutes and reused all labels.

## Prediction and complete lines

| Training | Policy KL ↓ | Full lines / 10,000 | Wins / 256 | Draws / 256 |
| --- | ---: | ---: | ---: | ---: |
| Standard 10M | 0.17762 | 7,297 | 200 | 256 |
| One then two, 10M | 0.20509 | 7,132 | 197 | 256 |
| One then two, 11.5M | 0.19456 | 7,194 | 197 | 256 |

The preselected measure was the change in how closely the policy
matched the 80/20 target on 8,192 boards. KL increased by 0.02747
[0.02478, 0.03019] at equal positions, a 15.47% rise in error. With
the extra 1.5M, KL was still 0.01694 higher [0.01428, 0.01968].

The 10M version solved 165 fewer lines, a change of −1.65 percentage
points [−2.29, −1.00]. At 11.5M the change was −1.03 [−1.66, −0.39].
Both converted three fewer won endings. Draw defense remained perfect
on the panel.

## Direct play

| First player vs second | 96 starts in 50 families | 320 additional families |
| --- | ---: | ---: |
| One then two, 10M vs standard | 43.23% [37.63, 48.50] | 44.14% [41.64, 46.64] |
| One then two, 11.5M vs standard | 47.40% [43.10, 52.08] | 50.16% [47.58, 52.73] |
| One then two, 11.5M vs 10M | No games | 50.39% [47.81, 52.89] |

At equal data the cheaper student won 107 games, drew 351 and lost
182 on the additional openings. The 11.5M student won 150, drew 342
and lost 148 against standard Book. It finished just five wins above
losses against the cheaper 10M student. The two comparisons against
standard Book give different point estimates, but the direct match
between the cheaper students provides little evidence that the
extra 1.5M improved play.

## The same rivals

| Training | 96 vs L1-long | 96 vs Pawn | 320 vs L1-long | 320 vs Pawn |
| --- | ---: | ---: | ---: | ---: |
| Standard 10M | 32.55% | 47.66% | 30.86% | 47.27% |
| One then two, 10M | 28.13% | 47.40% | 27.97% | 45.78% |
| One then two, 11.5M | 28.91% | 42.45% | 30.08% | 46.48% |

On the larger set the 10M changes were −2.89 points against L1-long
[−6.17, +0.39] and −1.48 against Pawn [−5.08, +2.11]. At 11.5M they
were −0.78 [−4.06, +2.50] and −0.78 [−4.45, +2.89]. All 1,536 games
from the original openings and all 5,760 from the larger set finished.
The totals include games reused for the control.

Every student had 982,214 parameters, the 80/20 policy blend, archive
value and seed 6411. They all made a single greedy network call with
two passes per decision. Each pairing kept both colors and counted
draws as half. The 95% intervals resample paired cases for the panels
and four-ply families for games. The two opening sets share the same
players. Neither provides an independent training replication.
