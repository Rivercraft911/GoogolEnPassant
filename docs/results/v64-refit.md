# Can the shorter schedules predict games at larger budgets?

*These forecasts were frozen before 180M training. See the [180M comparison](v65.md#forecast-check) for measured errors.*

Greedy Book uses 982,214 weights, two traversals per network call and no search. We update the estimates using a single seed's fully decayed players. Each update uses only the observations to date. The [original forecasts](v64-laws.md) remain fixed.

The latest [fit through 60M](#what-changed-at-60m) puts Book at **39.9–47.9% against L1-long at 180M** across the three trend models. The range describes disagreement among their point estimates. The model that best predicted policy error produced the lowest of those three match estimates.

## Forecasts through 10M

We saved the [four-point fit](../../benchmarks/results/v64-refit-10m.json) before measuring 30M. Book scored **32.55% against L1-long** and **47.66% against Pawn** at 10M. Holding these values constant gives the baseline for both later budgets. Each rival played 192 development games per budget on the same 96 openings with colors reversed.

| Assumption | 30M policy KL | 60M policy KL | 180M extrapolation |
| --- | ---: | ---: | ---: |
| Flat | 0.17762 | 0.17762 | 0.17762 |
| Zero floor | 0.12985 | 0.10717 | 0.07905 |
| Fitted floor | 0.14206 | 0.12745 | 0.11210 |

KL measures the extra prediction loss in nats when the student approximates the 80/20 blend of L1-long and the archive on 8,192 V59 boards. The exponent was 0.277 with the floor fixed at zero. With the floor estimated, the exponent grew to 0.466 and the floor was 0.0891 nats. The middle 95% of board resamples put the fitted floor between 0.0564 and 0.1114. No draw hit either exponent limit.

| Score rule | 30M vs L1-long | 30M vs Pawn | 60M vs L1-long | 60M vs Pawn |
| --- | ---: | ---: | ---: | ---: |
| Flat | 32.6% | 47.7% | 32.6% | 47.7% |
| Per doubling | 40.6% | 59.1% | 46.9% | 65.3% |
| From zero-floor KL | 36.9% | 55.8% | 40.0% | 59.3% |
| From fitted-floor KL | 35.3% | 54.0% | 37.2% | 56.2% |

Rules diverge at larger budgets. At 60M against L1-long, the middle 95% of resamples span 35.3–58.6% for the per-doubling rule and 30.7–44.0% for the fitted-floor rule. At 180M the corresponding point estimates are 57.1% and 39.3%. This is a poor basis for deciding if ordinary training can surpass the teacher. Neither the 180M training nor its games have run.

The [protocol](../training/v64-refit.md) resamples entire opening families and boards separately. It includes uncertainty in the policy fit when converting that fit to match scores. All values are conditional on the chosen rules, training data, one random seed and familiar development boards.

## What changed at 30M?

The observed 30M values were 0.14545 nats, 36.20% against L1-long and 54.17% against Pawn. The following errors use the forecasts made at 10M. A positive number means the observed value was higher. Absolute errors are the magnitudes of these entries.

| Rule | KL error, nats | L1-long error, pp | Pawn error, pp |
| --- | ---: | ---: | ---: |
| Flat | −0.03217 | +3.65 | +6.51 |
| Per doubling | | −4.42 | −4.97 |
| Zero floor | +0.01560 | −0.71 | −1.68 |
| Fitted floor | +0.00338 | +0.94 | +0.21 |

The [five-point fit](../../benchmarks/results/v64-refit-30m.json) puts the fitted floor at 0.10246 nats (0.09450–0.10921) with exponent 0.518. Fixing the floor at zero gives exponent 0.250. The two policy forecasts for 60M differ by 0.01645 nats. None of the 4,096 resamples hit an exponent boundary.

| New forecast | 60M KL | 60M vs L1-long | 60M vs Pawn | 180M KL | 180M vs L1-long | 180M vs Pawn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat | 0.14545 | 36.20% | 54.17% | 0.14545 | 36.20% | 54.17% |
| Per doubling | | 42.69% | 60.87% | | 51.07% | 68.57% |
| Zero floor | 0.11587 | 39.87% | 58.47% | 0.08804 | 44.07% | 62.73% |
| Fitted floor | 0.13232 | 37.45% | 55.89% | 0.11936 | 39.35% | 57.93% |

The fitted-floor rule was closest on KL and Pawn. The zero-floor rule was slightly closer on L1-long. At 60M the fitted-floor rule's middle 95% ranges are 0.12912–0.13547 nats, 33.87–41.10% against L1-long and 50.93–61.21% against Pawn. The 180M estimates remain extrapolations.

## What changed at 60M?

The measured values were **0.13322 nats**, **38.80% vs L1-long** and **59.90% vs Pawn**. These are the [original 96 starts](v64-laws.md#60m-result) used to fit the rules. The table gives observed minus predicted, keeping both earlier forecast dates.

| Forecast at | Rule | KL error, nats | L1-long error, pp | Pawn error, pp |
| ---: | --- | ---: | ---: | ---: |
| 10M | Flat | −0.04440 | +6.25 | +12.24 |
| 10M | Per doubling | | −8.13 | −5.39 |
| 10M | Zero floor | +0.02606 | −1.24 | +0.58 |
| 10M | Fitted floor | +0.00577 | +1.57 | +3.68 |
| 30M | Flat | −0.01222 | +2.60 | +5.73 |
| 30M | Per doubling | | −3.89 | −0.98 |
| 30M | Zero floor | +0.01736 | −1.07 | +1.42 |
| 30M | Fitted floor | +0.00090 | +1.35 | +4.01 |

The fitted floor predicted loss most closely at both dates. The zero-floor rule came closest against L1-long each time despite larger loss errors. The per-doubling rule repeatedly overpredicted the L1-long score. Loss alone gives limited guidance on game outcomes.

## Forecasts through 60M

The [six-point fit](../../benchmarks/results/v64-refit-60m.json) estimates a KL floor of 0.10415 nats (0.09878–0.10902) with exponent 0.526. A zero floor gives exponent 0.229. No resample hit an exponent limit.

| Rule at 180M | KL forecast and 95% interval | vs L1-long, 95% interval | vs Pawn, 95% interval |
| --- | ---: | ---: | ---: |
| Hold 60M flat | 0.13322 [0.13052, 0.13602] | 38.80% [35.06, 42.82] | 59.90% [55.65, 65.23] |
| Per doubling | | 47.86% [43.62, 52.39] | 67.82% [62.11, 74.13] |
| Zero floor | 0.09548 [0.09274, 0.09807] | 43.83% [40.37, 47.61] | 63.80% [58.62, 69.60] |
| Fitted floor | 0.12030 [0.11723, 0.12339] | 39.93% [37.26, 42.68] | 59.64% [55.12, 64.68] |

These regressions fit all observed budgets and may predict below the last score. The intervals resample boards and opening families. They omit seed variation, shifts in the training mixture and the choice of curve. The 180M point is three times the largest actual training set. No trend model predicts a point estimate above parity with L1-long. A different teacher, objective or architecture could change the curve.
