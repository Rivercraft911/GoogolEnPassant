# Can game outcomes tell us when L1-long is wrong?

**Picking by outcomes recovered 2.14 match points per hundred decisions relative to always choosing Blunder's move.** Compared with always following L1-long the estimate was −0.16, with a 95% interval of −0.41 to +0.08. The experiment assessed two proposed moves on each board. It could only select a better move if one player proposed it.

[Study design](../training/rev2-question.md) · [Choice results](../../benchmarks/results/v63-question-choices.json) · [Independent 10M games](rev2-confirmation.md)

The [repeatability check](rev2-selfplay.md) splits the same finishes by random draw to estimate how often they pick the same winner against a fixed pair of rivals.

## What happened when they disagreed?

The 469,142-parameter Blunder trained for 10M visits on the 80/20 blend, seed 6211. On 32,768 reserved V1 self-play histories we removed 155 ineligible decisions. Blunder and L1-long agreed on 23,541 and disagreed on 9,072. We selected 4,096 disagreements with at most 12 pieces and 4,096 with more. This sampling weights the two groups equally.

Each move received four paired finishes against each of V1 Book and V1 Blunder. The 10M player continued on the original side. Replaying the records checked 5,284,962 half-moves. Protected branches excluded 1,126 decisions. Equalizing the remaining groups removed 32 more, leaving **7,034 decisions** from distinct games. On the combined finishes the student's proposed move scored higher in 2,213 cases, the teacher's in 2,940, and they tied in 1,881. Four trials per opponent leave considerable noise in individual decisions.

## Does the winning move transfer to the other opponent?

Choose by the four finishes against one rival, then grade against the other rival. Give both moves equal weight on ties. Swap rivals and average within each game. Differences below are match points per 100 decisions. The 95% intervals resample 20,000 sets of games within material groups.

| Choice compared with baseline | All | 95% interval | Up to 12 pieces | More pieces |
| --- | ---: | ---: | ---: | ---: |
| Blunder vs L1-long | −2.30 | −2.67 to −1.93 | −1.81 | −2.80 |
| Outcomes vs L1-long | −0.16 | −0.41 to +0.08 | +0.29 | −0.62 |
| Outcomes vs Blunder | +2.14 | +1.83 to +2.45 | +2.10 | +2.18 |

The last row subtracts the first from the second within each game. The size of the recovery was similar across material groups. L1-long started with a smaller advantage in late positions.

### What if ties go to the teacher?

We looked at four cutoffs after seeing the results. Each direction of the comparison has four finishes per move. Half a match point is the smallest possible lead. The switch count is out of 14,068 decisions across the two directions. The scores include decisions where the rule kept the teacher's move.

| Minimum lead in four finishes | Switches | Change vs L1-long | Up to 12 pieces | More pieces |
| --- | ---: | ---: | ---: | ---: |
| Half a point | 3,837 | +0.03 | +0.52 | −0.45 |
| One point | 1,766 | +0.09 | +0.41 | −0.23 |
| One and a half | 769 | +0.08 | +0.26 | −0.11 |
| Two points | 303 | +0.05 | +0.11 | −0.02 |

We [fixed a separate check](../training/rev2-question.md#a-separate-late-game-check) for the 643 eligible late disagreements outside the original selection. It uses the smallest lead and keeps the teacher on ties. None of these rules is used to pick moves during normal play.

### Did the late result repeat?

**No clear gain.** The [held-out check](../../benchmarks/results/v63-question-late.json) kept 543 games. Protected branches removed 100. The change relative to L1-long was **−0.07 points per hundred** (95% interval −0.55 to +0.45). Of 1,086 choices across both rival directions, the rule switched to Blunder 228 times. The rivals gave the two moves equal scores 516 times.

The original and unused games come from the same reserved pool and use the same players. Even within this setting the unused decisions did not establish a benefit. We keep the existing 80/20 pretraining target. The separate training experiment uses only the 7,034 original decisions.

## Did the update make Blunder stronger?

**No clear improvement in 9,984 games.** The [updated player](../../benchmarks/results/v63-question-transfer.json) scored 49.09% against its original 10M parent, with 377 wins, 754 draws and 405 losses. Against L1-long its score changed by −0.26 percentage points (95% paired interval −1.80 to +1.26). We would keep the original model.

Each update started with the same 469,142-weight Blunder and used 110 Adam steps, batch 64, over the 7,034 decisions once. Two shuffle seeds shared the same examples across three ways to train. One used the difference in game outcomes. A control gave the same margin to the teacher's move. Another reversed the measured preference. All players could choose any legal move in the matches. No player consulted the teacher or played continuations during inference.

| Player | Score vs original Blunder | 95% interval | Score vs L1-long | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Original Blunder | — | — | 24.74% | 22.85–26.58% |
| Train on outcomes | 49.09% | 47.53–50.75% | 24.48% | 22.79–26.08% |
| Favor teacher | 48.63% | 46.92–50.46% | 23.70% | 22.10–25.41% |
| Reverse outcomes | 50.20% | 48.61–51.78% | 24.15% | 22.52–25.81% |

Outcomes scored 0.78 points better against L1-long than the imitation control (−0.93 to +2.33) and 0.33 better than reversal (−1.60 to +2.17). The direction of the labels had no reliable effect on play here. This tests one small update on selected disagreements. More accurate labels or broader coverage could change the result.

| Opening suite | Outcomes vs parent | Original vs L1-long | Outcomes vs L1-long | Change against L1-long, points | 95% paired interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Realistic | 48.14% | 24.22% | 23.83% | −0.39 | −2.92 to +2.63 |
| Balanced | 49.71% | 24.80% | 25.98% | +1.17 | −1.25 to +3.43 |
| Chaotic | 49.41% | 25.20% | 23.63% | −1.56 | −4.69 to +1.46 |

All games finished. Each suite had 128 starts and both colors. The original vs L1-long match used each start once per color. Every other matchup repeated that schedule at both update seeds. The combined summary was added after the individual results. It resamples the 208 distinct four-ply opening families across all 384 starts together. The two shuffles share one parent, so the intervals do not cover variation in pretraining.
