# Does Book pull further ahead of Blunder?

The [previous size study](../results/rev2-size.md) found a clear advantage for Book at 10M visits. The lead changed little from 1M to 10M, with different seeds and hardware across sizes. The new [local series](v64-local.md) supplies 60M verified positions and a saved optimizer path for Book. We specified this comparison while that path was at 40M visits, before evaluating the final 60M Book or fitting any new Blunder.

## Match the data and training

| Model | Weights | Width | Heads | Feed-forward width | Passes per move | Training budgets |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Book | 982,214 | 144 | 6 | 304 | 2 | 10M, 30M, 60M |
| Blunder | 469,142 | 96 | 4 | 192 | 2 | 10M, 30M, 60M |

Fit Blunder on the same Mac using the same code, seed 6411, three manifests, block order, within-block permutations, final short batches, Muon and AdamW schedules and learning-rate decay as Book. Train both on the original FP32 L1-long and archive blend, with archive value labels. The smaller width and feed-forward layers change the initialization even with the same seed. No position or teacher generation is needed. Each player makes a single greedy inference call without search.

Start Blunder from its own initialization. Complete each budget's full decay. Retain the state before the last quarter and restore it for the next budget. Check both optimizers, weights, counters, random state and learning-rate continuity. Compare every visit order against the corresponding Book. The three fits add 70M visits in total, of which 10M, 22.5M and 37.5M are new work. Save separate model records. Keep the existing Book files unchanged.

## What to measure

The main question is whether **Book's score against Blunder increases from 10M to 60M** on the [320 additional development families](../results/v64-suites.md). Use both colors of each opening. Also measure the two shorter changes. Against each common opponent, L1-long and Pawn, subtract Blunder's gain from Book's gain. Report a separate comparison on the original 96 starts. Use the same immediate draw claims, 320-ply cap after each opening, half credit for draws and full bounds for unfinished games. Use 20,000 paired draws of the four-ply families.

Report V59 policy KL, full puzzle lines, conversion of wins and defense of draws for both sizes. Compare changes on the same cases. Show measured student time separately. Equal visits give the sizes the same data and number of updates. They do not equalize computation. Distinguish a persistent lead from evidence that the lead grows. Even a clear increase on this seed would require replication. Neither the sealed tests nor any cloud training are part of this study.

## Training

Use the [local shell](v64-local.md#local-reproduction) after the corresponding Book has completed. Each [Blunder run](../../benchmarks/training/v64_blunder.py) verifies the original manifest, audit and data files. A short CPU test checks the logits and values immediately before and after restoring Blunder, interrupts the extended schedule, then compares every block's full optimizer and weight digest with an uninterrupted fit.

```sh
"$P" -B -m unittest tests.training.test_rev2_prefix
for budget in 10 30 60
do
  caffeinate -i nice -n 9 "$P" -Bu -m benchmarks.training.v64_blunder \
    --work "$W" --budget "$budget" --execute || break
done
```

The directories under `$W/v64/scale` are named `blunder-6411-10m`, `blunder-6411-30m` and `blunder-6411-60m`. Use a `STOP` file in the relevant directory to interrupt one run. Repeating the command after clearing the request restores the latest saved block.

## Paired evaluation

After both 60M series and the [expanded Book evaluation](../results/v64-suites.md) have finished, run the [comparison](../../benchmarks/reporting/v64_size.py) on CPU. It verifies the earlier Book results against the published receipts and replays the saved games. Each of the 416 starts has five pairings at each budget, played with both colors. Of the 12,480 games, 4,992 are reused and 7,488 are new.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_size --work "$W"
V64_SIZE_WORK="$W" nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_size
```

In `$W/v64/scale-eval/book-6411-size.json`, the primary estimate is `primary.changes.60m-10m.direct`. A positive change means Book scored more against Blunder than it did at 10M. Against each fixed rival, subtract Blunder's score from Book's on each opening and compare that gap across budgets. For incomplete games, subtract the upper bound from the lower bound and vice versa at both stages. Panel changes use the same sign, so a more negative gap in policy KL favors Book. Recompute the comparisons jointly within each opening or board to preserve correlations. The intervals cover variation across cases within this development sample. They omit variation across seeds.
