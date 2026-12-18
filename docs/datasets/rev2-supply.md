# Which positions can teach move consequences?

The current 10M training rows have about 30 legal moves each. The archive scores about two. On boards with at most 12 pieces only **22.5%** give two different scores, so a loss trained to distinguish good and bad moves has a much smaller sample late in the game.

## What was counted

The [coverage report](../../benchmarks/results/v63-coverage.json) describes all 10M rows as used and the 200M archive after the [V44 filter](quality.md#v44-check-the-existing-200m) and updated placement exclusions. The 10M set draws from the same underlying source. Never add the sample sizes. The pool here still needs a check for shared successor positions.

| Source | Piece count | Positions | At least two scores | Two scores differ | Legal moves scored |
| --- | --- | ---: | ---: | ---: | ---: |
| Current 10M | Any | 10,000,000 | 4,155,922 | 3,648,574 | 6.77% |
| Current 10M | 2–12 | 1,703,452 | 675,977 | 383,448 | 13.07% |
| Candidate pool | Any | 198,179,369 | 80,973,073 | 71,021,247 | 6.72% |
| Candidate pool | 2–12 | 34,213,173 | 13,113,321 | 7,382,841 | 12.74% |

Scores are the original normalized archive values. We count different recorded numbers even when they might represent a tiny or uncertain advantage. Rows with several equal scores can still demonstrate that a position has more than one acceptable move. The final column divides the number of scored moves by the number of legal moves across the boards in that row. Piece count approximates a game phase. It gives no information about how many turns remain.

The ten-million-row fits **do** get full legal distributions through the L1-long blend. Those probabilities prioritize moves. The counts above describe available move-specific archive values for learning the consequences of choosing badly. Even 180M boards from this distribution would give only about 6.7M late positions with two different archive scores. For comparison, the [exact endgame study](../results/rev2-consequences.md#give-exact-credit-in-endgames) grades every legal move on its much narrower material groups.

## Overlap checks

The [source check](../../benchmarks/results/v63-scale-supply.json) covers 400 training archives and the mask. The two extra files in the source manifest are development and blind data. The new exclusions use the same four orientations as V44. They remove 8,888 further placements. The V59 board panel, V61 protected puzzles, endgames and primary opening positions account for 8,338. The other 550 include development and supplemental opening roots and earlier positions on those lines. In the JSON, `book_root` and `book_branch` identify the V63 extra development file `extra/book.json`.

The actual 10M fits had **zero matches to those panels or opening roots**. Three archive placements matched a position after ten plies, before the end of a longer supplemental opening. Two were on realistic lines and one on a balanced line. The original [suite rule](../training/rev2.md#three-additional-opening-suites) allows shared early moves. The primary decision uses its own openings. Remove the three earlier placements as well when preparing the larger training set.

## Reproduce the counts

Use the [confirmation environment](../training/rev2-confirmation.md#preview-the-decision). The scan checks file digests, legal slot boundaries and score support, and writes only aggregate counts. It reads the existing archives in order. Related source games and later transpositions can remain.

```sh
"$P" -B -m benchmarks.data.rev2_supply --work "$W" --out "$W/v63/check/coverage.json"
```

The [sensitivity check](../../benchmarks/reporting/rev2_prefix_check.py) independently counts affected lines. After the main and supplemental reports are available, specify a size to replay the supplemental receipts and recalculate each score with the relevant lines removed. Retain the same three seed pairs, both colors and the same grouping of opening families. This check leaves the original scores intact.

```sh
"$P" -B -m benchmarks.reporting.rev2_prefix_check --work "$W" \
  --contract "$F/contract.json" --contract-sha256 "$PIN" --size book
```
