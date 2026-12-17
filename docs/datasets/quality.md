# Which positions can teach Echo something new?

**The main gap is feedback on the alternatives.** Of 200 million existing training rows, 118,376,067 have a score for only one move. We made a stricter filter, reserved a set of new tactical lines, and built an endgame exercise with a score for every choice. The current [family comparison](../training/model-family.md) still uses its original inputs.

## V44. Check the existing 200M

The [audit](../../benchmarks/results/v44-audit.json) covers 400 shards. The 180M view is part of this pool. We compared piece placements while ignoring castling rights, en passant and clocks, folding file reflections and color swaps with rank reflection. This deliberately merges some distinct chess states. We checked candidate collisions on all 64 squares.

| Filter applied in order | Rows removed |
| --- | ---: |
| Material and pawn capture constraints | 75,457 |
| Overlap with protected starting positions | 6,000 |
| Repeated placements among the survivors | 1,730,286 |
| **Remaining candidates** | **198,188,257** |

All 12,800 sampled rows, 32 per shard, passed legal-move and score format checks. Only 25,503 of the 377,598 legal moves in that sample had scores. Screening material and score format cannot establish historical reachability or engine accuracy. The candidate mask still needs checks against child positions and game ancestry before use.

**Current run.** Among the 61M planned rows, the stricter comparison found zero matches with public puzzle decisions or V27 development roots. It found 137,145 repeated placements, 13,517 material flags and 211 matches with the older V6 blind split. Reserve a fresh blind panel or remove the overlapping families before any further use of that older split.

## V45. Reserve more than attacking puzzles

We isolated [8,192 puzzles from distinct games](../../benchmarks/results/v45-puzzles.json) from a partial [Lichess export](https://database.lichess.org/#puzzles). The four rating bands start below 1700, then at 1700, 2000 and 2300. Each band has 1,024 starts for each color. There are 22,409 solver moves, including 2,616 lines that start without a check or capture. The set includes 1,049 defensive puzzles and 118 zugzwangs. Themes can overlap.

All 53,010 line placements passed checks against the historical index, older evaluations and public benchmark positions. We found 66 other immediate mates on 60 lines. The SSD record preserves those legal answers. Longer alternatives and shared game ancestry remain possible. Keep this set out of training and report the first miss separately from later mistakes.

## V46. Let the player try any legal move

We generated [59,087 four-piece positions](../../benchmarks/results/v46-endgames.json). A [one-step environment](../../benchmarks/selfplay/endgame.py) shows only the position and legal moves. It pays one point for a win, half for a draw and zero for a loss. Every move has a [Syzygy outcome](https://python-chess.readthedocs.io/en/stable/syzygy.html) from the original mover’s perspective with a fresh clock at each probe. We replayed all 771,258 moves after swapping colors and reflecting ranks.

We reserved knight versus pawn and bishop plus pawn versus king for diagnosis. That left 44,855 training candidates in six other material groups. No starting placement matched the 207,747,965 historical family keys. The two splits are disjoint through one move under reflections. We also excluded matches against protected placements and the V45 lines. Deeper transpositions remain possible.

| Frozen 10M Echo, 469,142 weights | Best outcome retained | Rate | Uniform legal choice |
| --- | ---: | ---: | ---: |
| All diagnostic positions | 13,671 / 14,232 | 96.06% | 47.93% |
| Only one move wins | 1,892 / 2,031 | 93.16% | 15.07% |
| Only one move draws | 2,288 / 2,428 | 94.23% | 16.50% |
| Only one quiet move draws | 768 / 855 | 89.82% | 14.34% |

A success means that one move kept the win or draw. These numbers cannot tell us whether Echo will finish the game. We defined the quiet subset after seeing the overall baseline. The mover starts out of check and its sole saving move neither captures nor checks. There are 2,806 such saves available in the training candidates.

**Next experiment.** Give one copy a reward only for the move it picked. Give another copy the full table of legal move outcomes and keep an unchanged control. Use the same roots, three matched seeds and the same update budget. Compare against shuffled rewards and monitor ordinary move loss. Then play both colors from fresh openings against a third rival. This tests how much the student can discover with sparse rewards before spending more on [short self-play continuations](../results/teachers.md).

## V49. Can Echo keep the win after a good start?

We gave the same frozen 10M Echo up to six turns on the 14,232 diagnostic starts. The [environment](../../benchmarks/selfplay/endgame_rollout.py) ends an episode as soon as Echo gives away a win or draw. It pays one point for keeping the original result through the limit or a successful game ending, and zero for losing it. The opponent always preserves the tablebase outcome. We played each start twice, changing only how the opponent breaks ties.

| Starting result | Starts | Kept after one turn | Kept through six turns | Second reply order, six turns |
| --- | ---: | ---: | ---: | ---: |
| Win | 5,767 | 5,478 | 5,146 | 5,168 |
| Draw | 8,465 | 8,193 | 8,112 | 8,126 |
| Total | 14,232 | 13,671 | 13,258 | 13,294 |

**The second reply order exposed 275 more problems.** After a correct first move, Echo slipped on 413 starts in the first run and 377 in the second. Only 102 failed in both. Of the first run's 413 later slips, 332 came from winning positions.

Keeping a win means it is still possible to win. In the first run Echo delivered 357 checkmates. The player always promotes to a queen. One failure required a different promotion. We used fresh-clock tablebase values and automatic endings. An opponent could have claimed a repetition in three retained wins, including at the six-turn limit. These [paired results](../../benchmarks/results/v49-rollouts.json) describe one player on synthetic positions.

**The longer lines changed the data filter.** A legal move from 1,394 of the 44,855 candidate starts could reach a placement seen deeper in the diagnostic. Removing those starts left 43,461. We also checked complete episodes against the recorded positions. That check rejected 26 of 1,024 random trial episodes from the remaining starts. New lines still need screening before any update.

The next test can compare two replies per start with twice as many distinct starts at equal cost. Keep the diagnostic separate and check ordinary play for regressions. No training used these episodes.
