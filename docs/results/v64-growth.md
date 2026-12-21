# Starting with one pass saved time and lost puzzle solutions

**Keep two passes throughout training.** Starting with a single pass
for 6M positions cut training and label time by 18.74% at 10M.
Investing those savings in fresh positions brought the budget to 11.5M.
That player still solved 103 fewer complete lines than ordinary 10M Book.

[Design](../training/v64-growth.md) · [Paired results](../../benchmarks/results/v64-growth.json) ·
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

## Direct play on the original starts

| Training | vs standard 10M | vs L1-long | vs Pawn |
| --- | ---: | ---: | ---: |
| Standard 10M | — | 32.55% | 47.66% |
| One then two, 10M | 43.23% [37.63, 48.50] | 28.13% | 47.40% |
| One then two, 11.5M | 47.40% [43.10, 52.08] | 28.91% | 42.45% |

Each matchup used both colors from 96 openings in 50 four-ply families.
All three Book players used 982,214 weights, two inference passes and
one greedy forward call per move. All shared seed 6411. The 95%
intervals resample the paired cases on the fixed panels or the
families in games. A [second evaluation](../training/v64-pass-games.md)
uses 320 additional development families.
