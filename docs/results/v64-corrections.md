# Where Book copies an expensive move

The first two 500K blocks contain **1,752 previously unseen positions** where Book and L1-long independently picked the same move, the 80/20 policy target retained it, and two Stockfish calls favored a recorded alternative by at least 0.10 expected points. This is 0.1752% of the million positions screened. The archive already contained both move scores in these cases.

[Training and evaluation plan](../training/v64-corrections.md) · [Audit counts](../../benchmarks/results/v64-correct-audit.json) · [Rebuild the audit](../../benchmarks/reporting/v64_correct_audit.py)

## What would change?

The frozen Book has 982,214 weights, trained on 10M visits with seed 6221. L1-long supplied 80% of the policy target. On a board where its favorite leads the runner-up by more than 0.25 in probability, even the entire 20% archive share on that runner-up cannot overturn the lead. In the 1,752 cases above, **1,363 had such a lead**. This concerns the target distribution on known training positions. It puts no fixed ceiling on the strength of the trained network.

On the first block, 4,750 scored L1 favorites trailed the archive's best score by over 0.10. In 2,548 of them the blend already changed the top choice to a move with a higher score. On the remaining 2,202 the model chose L1's move 1,811 times. One of these shared choices matched an original training placement. The second block had 1,804 shared choices outside the parent's training set.

| Selected positions | Boards | Alternative better / equal / worse at 16K | Mean gain per 100 decisions at 16K | Both budgets favor alternative by ≥0.10 |
| --- | ---: | ---: | ---: | ---: |
| Shared unseen, block 0 | 1,810 | 1,444 / 259 / 107 | +26.13 (+24.88 to +27.39) | 858 |
| Shared unseen, block 1 | 1,804 | 1,470 / 230 / 104 | +27.26 (+26.01 to +28.53) | 894 |
| Random small archive gaps, block 0 | 512 | 227 / 138 / 147 | +1.45 | 33 |
| Blend already changed favorite, block 0 | 512 | 436 / 53 / 23 | +30.77 | 281 |

Each number compares the first best-scored archive move with L1's favorite. The last two rows omit the shared-choice requirement. The interval is a 95% bootstrap over positions, conditional on Book, this source and the judge. Stockfish 19 evaluated each distinct child with a fresh game state at 4,096 and 16,384 requested nodes. A check in which both budgets agree can still be wrong. The two calls share engine biases with one another and the archive. Earlier move history was unavailable.

Replacing the shared favorite by the archive move on **all** such disagreements, without first selecting winners from the judge, would have gained 0.095 expected points per 100 original rows in block 0. This weights unchanged choices as zero and includes moves the judge rated worse. The small total reflects how rarely these cases occur. The next question is whether giving the learner more of this evidence changes decisions on other boards.

## How many mistakes does the first filter miss?

The first random sample suggested looking at L1 favorites with **no archive score**. We fixed a second test before inspecting the new 4,096 uniform positions in blocks 10–11. Book and L1 agreed on 3,102 of them. On 139 of these shared choices, Stockfish favored the archive alternative by at least 0.10 at both budgets. The original rule found 8 of those 139. The broader rule found 125.

| Among the 3,102 shared choices | Positions | Both budgets favor archive by ≥0.10 | Both favor shared move by ≥0.10 |
| --- | ---: | ---: | ---: |
| Shared favorite unscored, blend keeps it | 467 | 54 | 3 |
| Shared favorite unscored, blend changes it | 396 | 54 | 1 |
| Scored gap over 0.10, blend keeps favorite | 15 | 8 | 1 |
| Scored gap over 0.10, blend changes favorite | 15 | 9 | 0 |
| Remaining shared choices | 2,209 | 14 | 6 |

On **all 863 unscored shared choices**, the archive alternative gained 5.89 expected points per 100 decisions at the deeper budget (95% interval +4.87 to +6.97). A missing score does not prove a mistake. Only 108 passed both checks and three of the first 136 strong preferences reversed at the second budget. The follow-up still requires explicit grades.

At this sample's frequencies the broader screen would find about 30,500 candidate corrections per million boards. The estimated budget is 98,894 requested engine nodes per correction if both moves are evaluated at 4,096 nodes and only strong preferences rechecked at 16,384. This excludes neural inference and data handling. The actual two-budget audit of all 4,096 boards took about 90 seconds on two single-thread CPU workers. The proposed shift would transfer 33.27 units of probability on the 125 pairs, 8.12 per thousand sampled boards. In 63 cases the ordinary blended target already favored a different move. This measures label availability, before any estimate of strength gained from changing these targets.

[Discovery and replication](../../benchmarks/results/v64-correct-omitted.json) · [Measurement code](../../benchmarks/reporting/v64_correct_omitted.py)
