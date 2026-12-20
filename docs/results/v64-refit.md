# Can the shorter schedules predict games at larger budgets?

Greedy Book uses 982,214 weights, two traversals per network call and no search. We update the estimates using a single seed's fully decayed players. Each update uses only the observations to date. The [original forecasts](v64-laws.md) remain fixed.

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
