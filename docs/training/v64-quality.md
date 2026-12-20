# Do lower losses translate to better choices?

Book's policy error measures imitation on 8,192 familiar V59 boards. A player that exactly matched the training target would choose the blend's highest probability move. How good would that move be relative to L1-long? As the fit improves, do the students make better decisions on the same boards?

This development check follows the early puzzle comparisons. The 30M and 60M results were unknown when specifying it. It uses only the existing V59 inputs, outside the [180M selection](../results/rev2-laws.md). Do not train on any new grades. Keep full games, puzzles and endgames as the decision criteria for scaling.

## Players and judge

* Use all 8,192 positions, including easy agreements. Select the first maximum in the stored legal order for L1-long, the 80/20 policy, the best scored archive move and each 982,214-weight Book fit at 2M, 4M, 8M, 10M, 30M and 60M. Use the same legal choices, two passes, seed 6411 and CPU batches as the [loss study](v64-evaluation.md). Check each player's published agreement and policy error. No player can see a reply or make a second call.
* Deduplicate identical actions within a board. Reconstruct the normalized board with the player to move as White. Score each distinct child at 4,096 and 16,384 requested nodes using the [correction judge](../../benchmarks/evaluation/v64_correct.py). Use Stockfish 19 with one thread, 1 MiB hash, no tablebases and a fresh game for every child and budget. Count a terminal result directly. Otherwise use the last complete win/draw/loss estimate, from the original mover's perspective. Count a draw as half. The same child has the same grade for every player.
* The primary estimate is the paired change from 10M to 60M across the whole panel at 16,384 nodes. Compare each player, the archive and the blend with L1-long. Also report the gap to the blend, early changes and changes against 10M. Report differences as expected points per 100 decisions with a 95% interval from 20,000 paired resamples of positions. Check direction at 4,096 nodes. Inspect up to 12 pieces and more than 12 pieces separately. These secondary comparisons are descriptive.

## Teacher disagreements

Before examining student moves, flag positions where the archive's best scored move leads L1-long's favorite by at least 0.10 expected points at **4,096** nodes. Separate cases where the 80/20 blend retained L1-long's favorite from those where it changed the favorite. Count how many remain above the same threshold at 16,384 nodes. On the original flagged sets measure the frequency with which each player chooses L1-long's move and the mean difference in grade from L1-long at 16,384 nodes. Include all other choices. Apply the same check in the opposite direction as a control. Do not select a group based on the student's output.

Stockfish also contributed to archive supervision. The larger search shares its biases and can reverse a grade. These are estimates under one judge on familiar positions without move history. They cannot give an Elo, establish a ceiling, or replace independent games. An exact fit to the blend is a reference for the training objective. A real student can choose a different, better move.

## Follow-up on agreement

After inspecting the 2M through 10M decisions, split the sample according to whether L1-long and the 80/20 blend select the same move. At 16,384 nodes, count student choices of either favorite and of other moves. Separate the expected gains and losses from disagreeing with L1-long, both expressed over all boards. Compare 2M with 10M descriptively. For the later runs, compare 10M with 30M and 60M using these fixed subsets and paired intervals. The 30M and 60M results are still unknown at this point. This follow-up asks which decisions account for any improvement. It does not make the two groups comparable in difficulty.

## Reproduce

Use the [local setup](v64-local.md#local-reproduction) after the corresponding loss report. The [evaluator](../../benchmarks/evaluation/v64_quality.py) uses a single judge worker and saves completed groups of 64 boards on the SSD. Change the final budget to 30 and then 60 to extend the cache. It scores only newly encountered actions. The [summary](../../benchmarks/reporting/v64_quality.py) resamples counts of identical paired differences on the discrete win/draw/loss scale. Each outcome has units of 1/2,000 before conversion to expected points.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_quality --work "$W" --through 10 --execute
```

Omit `--execute` to compute the same report from verified grades. Either mode recomputes predictions and verifies the checksums of the finished players and the full panel. The separate agreement report references the checksum of the complete grade summary. Use `work/v64/scale-eval/STOP` to halt grading between boards. A restart checks completed groups before publishing a summary.
