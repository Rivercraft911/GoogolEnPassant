# Which positions can teach move consequences?

The original 10M training rows have about 30 legal moves each. The archive scores about two. On boards with at most 12 pieces only **22.5%** give two different scores, so a loss trained to distinguish good and bad moves has a much smaller sample late in the game.

## What was counted

The [coverage report](../../benchmarks/results/v63-coverage.json) describes all 10M rows as used and the 200M archive after the [V44 filter](quality.md#v44-check-the-existing-200m) and updated placement exclusions. The 10M set draws from the same underlying source. Never add the sample sizes. These counts precede the additional one-move check below.

| Source | Piece count | Positions | At least two scores | Two scores differ | Legal moves scored |
| --- | --- | ---: | ---: | ---: | ---: |
| Original 10M | Any | 10,000,000 | 4,155,922 | 3,648,574 | 6.77% |
| Original 10M | 2–12 | 1,703,452 | 675,977 | 383,448 | 13.07% |
| Candidate pool | Any | 198,179,369 | 80,973,073 | 71,021,247 | 6.72% |
| Candidate pool | 2–12 | 34,213,173 | 13,113,321 | 7,382,841 | 12.74% |

Scores are the original normalized archive values. We count different recorded numbers even when they might represent a tiny or uncertain advantage. Rows with several equal scores can still demonstrate that a position has more than one acceptable move. The final column divides the number of scored moves by the number of legal moves across the boards in that row. Piece count approximates a game phase. It gives no information about how many turns remain.

The ten-million-row fits **do** get full legal distributions through the L1-long blend. Those probabilities prioritize moves. The counts above describe available move-specific archive values for learning the consequences of choosing badly. Even 180M boards from this distribution would give only about 6.7M late positions with two different archive scores. For comparison, the [exact endgame study](../results/rev2-consequences.md#give-exact-credit-in-endgames) grades every legal move on its much narrower material groups.

## Overlap checks

The [source check](../../benchmarks/results/v63-scale-supply.json) covers 400 training archives and the mask. The two extra files in the source manifest are development and blind data. The new exclusions use the same four orientations as V44. They remove 8,888 further placements. The V59 board panel, V61 protected puzzles, endgames and primary opening positions account for 8,338. The other 550 include development and supplemental opening roots and earlier positions on those lines. In the JSON, `book_root` and `book_branch` identify the V63 extra development file `extra/book.json`.

The actual 10M fits had **zero matches to those panels or opening roots**. Three archive placements matched a position after ten plies, before the end of a longer supplemental opening. Two were on realistic lines and one on a balanced line. The original [suite rule](../training/rev2.md#three-additional-opening-suites) allows shared early moves. The primary decision uses its own openings. The larger selection excludes those earlier placements too.

## How many examples are distinct?

All **10,000,000 inputs** in the confirmed fits were distinct. The original 5M and the next 5M had no identical inputs in common. They shared 79 placements when ignoring castling rights and en passant. Allowing all four orientations raised the count to 1,120 families. The [replay test](../training/rev2-scaling.md#a-local-test-of-the-value-of-fresh-examples) compares those next 5M examples with another visit to each of the first 5M.

| [Training selection](../../benchmarks/results/v63-scale-holdout-exposure.json) | Board inputs | Piece placements | Placement families |
| --- | ---: | ---: | ---: |
| Distinct in confirmed 10M | 10,000,000 | 9,999,337 | 9,990,448 |
| Distinct in filtered 30M | 30,000,000 | 30,000,000 | 30,000,000 |
| Shared by confirmed 10M and first filtered 10M | 490,068 | 490,566 | 496,035 |
| Shared by confirmed 10M and filtered 30M | 2,676,772 | 2,678,052 | 2,692,504 |

The revised 30M contain **27,323,228 board inputs absent from the confirmed 10M**. They contain 30M different placement families even when accounting for all four orientations. The [earlier selection](../../benchmarks/results/v63-exposure.json) shared 2,675,610 inputs with the confirmed fits. The two indices differ because the revised one protects the next match openings. Start each pair from scratch to avoid repeating positions from the confirmed runs.

The [counter](../../benchmarks/data/rev2_exposure.py) sorts the exact board representation after orienting it to the side to move. An input includes pieces, castling rights and the en passant file. A placement counts pieces alone. A family combines the placement with its file reflection and both versions with colors swapped and ranks reversed. Some reflections describe different chess decisions. None of these counts establish how many games produced the positions.

```sh
"$P" -B -m benchmarks.data.rev2_exposure --work "$W" --pool "$W/v63/scale-holdout" \
  --selection ee67b8376b95027c3fa1f6abdd7311309d9fce4efefe1fc458feac7d4ad519f1
```

## Selection for a 180M run

The [training index](../../benchmarks/results/v63-scale-holdout.json) keeps the first 180,000,000 eligible rows in archive order. It uses a bit mask and 360 block descriptions on the SSD. The Mac can generate teacher targets in blocks of 500,000.

| Stage | Rows removed | Remaining |
| --- | ---: | ---: |
| V44 exclusions | 1,811,743 | 198,188,257 |
| Board matches a protected placement | 171,585 | 198,016,672 |
| A legal move reaches a protected placement | 562,389 | 197,454,283 |
| Set aside for later | 17,454,283 | 180,000,000 |

The scanner protects 25,184,458 placement hashes across four orientations, including successors of protected positions. It uses the model's queen promotion rule. A [separate scan](../../benchmarks/results/v63-scale-opening-audit.json) found zero contacts with the 288 new starts and their successors. Shared game origins and later transpositions remain possible.

The [original index](../../benchmarks/results/v63-scale-pool.json) left 197,460,891 rows and passed a [reader check](../../benchmarks/results/v63-scale-verified.json). Only two unused realistic openings passed our overlap test. Reserving the [new suites](rev2-scale-openings.md) first excluded another 6,608 rows across all 400 files. Comparing the two selection masks showed 6,188 rows removed from the first 180M and 6,188 later rows added. Keep the original index to reproduce the screening step and the storage samples.

The [new reader check](../../benchmarks/results/v63-scale-holdout-verification.json) verified the mask and block map. It rebuilt blocks 1, 60, 120, 240 and 360, covering 2.5M rows across the selection. Among the selected boards, 31,059,230 have at most 12 pieces. Of those, 6,689,670 have two different scores. Most of the late positions will still need extra evaluations to train a comparison between alternatives.

## How much space do teacher labels take?

The [completed 180M run](../training/v65.md#what-the-mac-completed) used 33.85 GB for all 360 blocks, including the boards and both sets of targets. This left 17,454,283 eligible rows outside the selection. The measurements below come from the earlier storage pilot.

The [compression check](../../benchmarks/results/v63-scale-profile.json) measured complete training files, including the boards, archive scores and teacher policy. An existing block of 500,000 rows went from 433.50 MB to 96.03 MB. We also labeled 8,192 evenly spaced positions in each of the five sampled blocks above. Those files averaged 188.7 bytes per row after compression. At that rate 30M positions need 5.66 GB and 180M need 33.97 GB. Both figures are estimates in decimal units and exclude the original archives, working space and model checkpoints.

For each file we compared every byte of all six training tensors after loading the two formats. All hashes matched both with archive targets alone and with the 80% teacher blend. This checks reconstruction on the samples. It does not establish the throughput of a full training run or the final size of all 360 blocks.

## How often does the archive change the teacher's first choice?

For the pilot we prepared and verified **one 500,000-position block out of 360**. The [first block](../../benchmarks/results/v63-scale-labels-500k.json) took 114 seconds to prepare and occupied 95.07 MB. At the same speed, the remaining 359 blocks would take about 11 hours 22 minutes on the Mac, before verification or transfer. Sustained speed may vary with power and temperature. The [completed run](../training/v65.md#what-the-mac-completed) reused the first 60M labels.

The 80/20 training target picked a different move from L1-long on 99,431 boards (19.89%). In 88,061 of those switches the archive had **no score for L1-long's move**. That leaves 11,370 boards (2.27% of the block) where the archive actually scored the teacher's move below another choice and the blend changed its top move. A target switch alone cannot tell us which move plays better. Archive order determines the first block. Its mix of positions may differ from the full 180M.

The independent CPU sample reproduced all 256 first choices over 7,334 legal moves. The maximum probability difference was 0.00000164. The separate Metal audit also reproduced all sampled first choices.

Run the [label check](../../benchmarks/reporting/rev2_scale_labels.py) on the actual training files after the [selection and label audits](../training/rev2-scaling.md). It uses the training loader to compute the 80/20 policy on each board. Compare the first maximum in stored legal move order with the teacher's first maximum. Keep three types of switches separate.

* The archive scored the new choice but gave the teacher's move no score. The training target can change even though the archive never compared the two.
* The archive scored both and preferred a different move. Count these separately for cases where the teacher's choice trails the best recorded score by over 0.10. These are disagreements with one recorded evaluation. A change need not recover the entire gap.
* The scores tie and floating-point rounding produced a tie for the lead. These carry no evidence of a preference.

Count ties for the best recorded score as agreement with the archive. Use one group per 20 blocks to show how the first 10M differ from the rest. Also split by whether there are at most 12 pieces. These are target comparisons. Measure the trained players separately.

For each block, sample 256 boards without replacement using seed `[7113, block_index]`. Restore the pieces, castling rights and en passant from the mover's coordinates. Compare the complete legal move set with python-chess, run the match policy on CPU and put the probabilities back in archive order. Flag any top-choice changes and stop on a probability difference over 0.00001. Recalculate the blended distribution in NumPy and compare it with the training loader. The [cache audit](../../benchmarks/data/rev2_scale_cache.py) separately checks all source arrays and teacher support, with a different sample for teacher inference.

```sh
N=1
SELECTION=ee67b8376b95027c3fa1f6abdd7311309d9fce4efefe1fc458feac7d4ad519f1
MANIFEST=$(shasum -a 256 "$W/v63/scale-cache/manifest$N.json" | cut -d ' ' -f 1)
"$P" -B -m benchmarks.reporting.rev2_scale_labels --work "$W" --blocks "$N" \
  --selection "$SELECTION" --manifest "$MANIFEST" --out "$W/v63/check/label-check-$N-final.json"
```

## Reproduce the counts

Use the [confirmation environment](../training/rev2-confirmation.md#preview-the-decision). The scan checks file digests, legal slot boundaries and score support, and writes only aggregate counts. It reads the existing archives in order. Related source games and later transpositions can remain.

```sh
"$P" -B -m benchmarks.data.rev2_supply --work "$W" --out "$W/v63/check/coverage.json"
```

Rebuild and check the original index from the same source files on the Mac. Then follow the [opening reservation and index checks](rev2-scale-openings.md#reproduce-on-the-ssd) to prepare the training selection in a separate directory.

```sh
POOL="$W/v63/scale-pool"
"$P" -B -m benchmarks.data.rev2_scale_pool --work "$W" --out "$POOL"
"$P" -B -m benchmarks.data.rev2_scale_read --work "$W" --pool "$POOL" \
  --summary-sha256 a687e348a74788a8b1002b7e4b5fa861d548b75a690aba612506b791a9ca15ab
"$P" -B -m benchmarks.data.rev2_scale_profile --work "$W" \
  --summary-sha256 a687e348a74788a8b1002b7e4b5fa861d548b75a690aba612506b791a9ca15ab \
  --out "$W/v63/check/scale-profile.json"
```

The [sensitivity check](../../benchmarks/reporting/rev2_prefix_check.py) independently counts affected lines. After the main and supplemental reports are available, specify a size to replay the supplemental receipts and recalculate each score with the relevant lines removed. Retain the same three seed pairs, both colors and the same grouping of opening families. This check leaves the original scores intact.

```sh
"$P" -B -m benchmarks.reporting.rev2_prefix_check --work "$W" \
  --contract "$F/contract.json" --contract-sha256 "$PIN" --size book
```
