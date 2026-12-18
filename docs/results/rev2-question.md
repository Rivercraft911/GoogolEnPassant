# Can game outcomes tell us when L1-long is wrong?

**Picking by outcomes recovered 2.14 match points per hundred decisions relative to always choosing Blunder's move.** Compared with always following L1-long the estimate was −0.16, with a 95% interval of −0.41 to +0.08. The experiment assessed two proposed moves on each board. It could only select a better move if one player proposed it.

[Study design](../training/rev2-question.md) · [Choice results](../../benchmarks/results/v63-question-choices.json) · [Independent 10M games](rev2-confirmation.md)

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
