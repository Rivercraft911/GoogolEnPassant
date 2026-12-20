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

## What the update has to beat

Start each arm from the same 10M Book. Spend 256 Adam steps on one pass over 32,768 positions. All arms see 28,672 identical ordinary examples. The edited and unedited arms also see the same 4,096 selected boards. They differ only in the policy targets for those boards. Ordinary replay replaces the 4,096 with more random examples. Each arm runs twice with different shuffles. Both runs share one pretrained checkpoint and the same examples.

Every model chooses its highest probability move in one forward call. Game scores include half a point for a draw. The paired intervals resample opening families after averaging colors and shuffles. The move test uses a new 16,384-node evaluation after each distinct move, including the frozen and updated policies' choices. An error means at least 0.10 expected points behind the recorded candidate. This definition misses stronger moves absent from the comparison.

The [advance criteria](../training/v64-corrections.md#matched-pilot) require at least 55% against **each** control with both lower 95% endpoints over 50%. The edited model must also reduce errors on difficult decisions, preserve performance against L1-long and Pawn, and pass the ordinary-board and safety checks. None of these tests use the reserved scale suites.

## First pilot · swap the two probabilities

**Keep the swap out of the larger run.** It improved puzzle solving but missed both direct-play thresholds. The mean conversion rate on winning endings fell 2.54 percentage points against ordinary replay (95% interval −5.08 to −0.20), beyond the two-point allowance. The paired comparison to unedited examples was less certain (−1.17 points, −3.13 to +0.59).

| Edited Book against | Wins | Draws | Losses | Score | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same boards, unedited | 101 | 191 | 92 | 51.17% | 48.67–53.96% |
| Ordinary replay | 100 | 190 | 94 | 50.78% | 47.62–54.17% |
| Frozen 10M parent | 86 | 201 | 97 | 48.57% | 45.15–52.08% |
| L1-long | 30 | 154 | 200 | 27.86% | 24.29–31.51% |
| Pawn | 99 | 199 | 86 | 51.69% | 47.44–56.17% |

There were 3,456 completed games across nine pairings, using 96 older V63 development starts from 49 four-ply families. Against L1-long, unedited and replay scored 27.34% and 25.39%. Against Pawn, they scored 50.65% and 51.95%. Every paired interval for the change against a common opponent included zero.

| Development measurement | Edited | Unedited | Replay | Frozen parent |
| --- | ---: | ---: | ---: | ---: |
| Errors on 1,681 shared proposals | 59.13% | 59.28% | 59.46% | 59.85% |
| Errors on 4,096 uniform decisions | 9.78% | 9.81% | 9.67% | 9.59% |
| Full lines solved on 10,000 puzzles | 74.22% | 73.85% | 73.20% | 73.32% |
| Wins converted on 256 endings | 77.93% | 79.10% | 80.47% | 78.91% |
| Draws held on 256 endings | 100% | 100% | 100% | 100% |

Against unedited labels the swap gained 0.056 expected points per 100 shared proposals (−0.018 to +0.148) and 0.001 per 100 uniform decisions (−0.069 to +0.078). On uniform decisions the change versus replay was −0.082 (−0.195 to +0.026). Fifteen cases occurred in both panels. No training placements appeared in either. The puzzle improvement over unedited labels was +0.365 percentage points (+0.205 to +0.530).

### Which mistakes changed?

The target swap transferred 16.50 probability points on average. It put the archive move first on all 4,096 selected boards. After training, edited Book chose it on only 0.62% of those examples, averaging both shuffles. Unedited Book chose it on 0.37%.

On unseen proposals the edits lowered the shared move's probability by 1.59 points relative to unedited labels. The archive alternative gained 0.37 points. Most of the removed probability went to other moves. On 1,643 boards with three or more legal choices, the archive move's average share of the distribution excluding the shared choice fell from 32.98% to 32.58%.

The frozen parent made 1,006 serious errors on the 1,681 proposals. Only 53 were among the 69 boards where the archive move had at least 80% of the favorite's probability. **All 29 choices of the archive move** across both edited shuffles came from those 69 boards. On the 1,386 boards where the parent preferred its move by more than two to one, there were 819 errors. The edited model never switched to the archive move on those boards. One third move repaired an error across the two shuffles. These ratios are exploratory. They suggest a single small update can flip close decisions while leaving most confident errors intact.

[Verified games and move grades](../../benchmarks/results/v64-correct-narrow.json) · [Preference measurements](../../benchmarks/results/v64-correct-narrow-mechanism.json)

## Second pilot · include unscored favorites

The broader filter found a much larger supply of corrections. From 65,536 proposals on four new blocks, Book and L1 shared 43,511 choices. Of these, 7,986 cleared the shallow check. **6,268 cleared both checks.** Weighting each sample by its block's eligible population gives about 30,800 corrections per million original positions. The earlier uniform study predicted 30,500. The screen requested up to 618 million engine nodes, about 98,600 per accepted correction. Stockfish reported 473 million nodes actually searched.

Of the 4,096 selected training examples, 3,670 lacked an archive grade for the shared favorite. The original blend favored a different move in 1,962 cases, including 1,875 where it already favored the archive alternative. Moving 80% of the shared move's probability transferred 27.78 probability points on average. The alternative ended up first on 4,091 of the 4,096 boards. A third move remained first on five.

**Keep the broader edit out of the larger run too.** It met the tactical and endgame margins. It missed both head-to-head thresholds and failed to reduce serious errors against replay. There were 4,608 completed games across nine pairings on 128 V61 development starts, each from a different four-ply family. The sets of openings differ between the two pilots. Compare arms within a pilot.

| Edited Book against | Wins | Draws | Losses | Score | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same boards, unedited | 129 | 253 | 130 | 49.90% | 47.85–51.95% |
| Ordinary replay | 124 | 261 | 127 | 49.71% | 47.17–52.25% |
| Frozen 10M parent | 128 | 256 | 128 | 50.00% | 47.07–52.93% |
| L1-long | 54 | 204 | 254 | 30.47% | 26.46–34.57% |
| Pawn | 133 | 257 | 122 | 51.07% | 47.07–54.98% |

Against L1-long the unedited and replay controls scored 31.93% and 33.11%. Edited Book trailed replay by 2.64 percentage points (−5.57 to +0.39). Against Pawn the controls scored 51.56% and 50.98%. Every paired common-opponent interval included zero.

| Development measurement | Edited | Unedited | Replay | Frozen parent |
| --- | ---: | ---: | ---: | ---: |
| Errors on 1,681 shared proposals | 17.58% | 17.64% | 17.55% | 17.61% |
| Errors on 4,096 uniform decisions | 9.89% | 9.89% | 9.88% | 9.86% |
| Full lines solved on 10,000 puzzles | 73.36% | 73.40% | 73.20% | 73.32% |
| Wins converted on 256 endings | 79.69% | 80.27% | 79.88% | 78.91% |
| Draws held on 256 endings | 100% | 100% | 100% | 100% |

Against unedited examples the policy change cost an estimated 0.012 points per 100 shared proposals (−0.089 to +0.046 for the signed change) and 0.023 per 100 uniform decisions (−0.089 to +0.037). The two panels shared seven cases. Neither shared any training placements.

The earlier pattern repeated. All 16 choices of the challenger over both shuffles came from the 116 boards where the frozen model already gave it at least 80% of the favorite's probability. Of 296 serious errors, 216 occurred where the favorite led by more than two to one. None of these were repaired. Across the entire challenge, the edits fixed four errors and introduced three across both shuffles. Replay fixed four and introduced two.

On unseen proposals the favorite lost 1.40 probability points compared with unedited training. The challenger gained 0.13. The edited model still chose the challenger on just 0.70% of the selected training examples. These trials show why increasing the number of similar labels alone looks unpromising for a short continuation. They leave open what longer training or different representations would do.

[Verified games and move grades](../../benchmarks/results/v64-correct-broad.json) · [Preference measurements](../../benchmarks/results/v64-correct-broad-mechanism.json)

## Can Book recognize its confident mistakes?

**The 69-weight linear readout failed.** It repaired 2 of 158 serious mistakes. On 158 comparable boards where the shared favorite was already better, it displaced that move 11 times. Even giving every ungraded third choice the most favorable interpretation would leave the readout below both required thresholds.

The [frozen readout test](../training/v64-corrections.md#can-a-frozen-book-identify-its-confident-mistakes) used the original 982,214-weight Book with no continuation updates. Its two policy branches expose 32 judge activations and 32 direct endpoint products for each legal move. The new linear score combines these with five confidence features. Book plus this readout uses **982,283 weights** and still chooses freely among all legal moves in one call. The older [Duel experiment](duel.md) compared only the model's top two moves and trained on a teacher mixture.

The earlier correction pools contained many serious mistakes and few equally clear examples favoring Book. We added the missing 16,384-node checks on 1,914 boards where the shallow grade preferred Book by at least 0.10. Positive and negative examples both require an advantage of at least 0.10 at both budgets.

| Sample | Errors | Verified favorites |
| --- | ---: | ---: |
| Training sources from both pilots | 12,230 | 660 |
| Book prefers its choice by more than two to one | 9,330 | 541 |
| Assigned to training before matching | 6,101 | 364 |
| Assigned to the test before matching | 3,229 | 177 |
| Matched training boards | 344 | 344 |
| Matched test boards | 158 | 158 |

The split uses distinct canonical placements outside the original 10M. Pairs share source category and material range. In test pairs the mean absolute differences in Book's and L1's top probabilities were 1.38 and 2.32 percentage points. The mean absolute difference in Book's log probability ratio was 0.064. This deliberate balance cannot estimate how often corrections would help in ordinary games.

| Held-out result | Repairs | Verified favorites displaced | Net per 100 pairs | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Confidence alone | 0 | 0 | 0.00 | 0.00 to 0.00 |
| Full readout | 2 | 11 | −5.70 | −10.13 to −1.27 |
| Shuffled labels, mean of 32 fits | 0.91 | 33.44 | −20.59 | −23.54 to −17.70 |

Net counts repairs minus displacements. We resampled the 158 whole matched pairs. Relative to the shuffled control, the readout gained 14.89 net corrections per 100 pairs (+10.84 to +18.89). It lost 5.70 against confidence alone. The readout ranked the true mistake as more likely than its paired counterexample on 231 of 344 training pairs (67.15%) and 78 of 158 test pairs (49.37%, interval 41.77–56.96%). Confidence alone ranked 98 test pairs correctly (62.03%) without changing a move.

On the 158 error boards, the readout picked 12 third moves in addition to the two confirmed repairs. On the control boards, ten of the 11 displacements were third moves. These other moves were ungraded. Our strict rule credits only a known repair and counts all displaced favorites against the readout. Even if every third move on an error board repaired it and every such move on a control board was safe, the repair rate would reach only 14/158 (8.86%) and net would reach 13/158 (+8.23 per 100 pairs). The thresholds were 20% and +10.

These results rule out this particular frozen linear correction. They do not show that Book's earlier layers lack information about consequences. Any follow-up should first show it can distinguish costly mistakes from similarly confident correct decisions on new positions.

[Readout results](../../benchmarks/results/v64-correct-readout.json) · [Pair construction](../../benchmarks/data/v64_correct_readout.py) · [Fit and scoring](../../benchmarks/training/v64_correct_readout.py)
