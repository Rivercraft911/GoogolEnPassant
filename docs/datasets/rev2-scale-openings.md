# Match openings for larger training runs

These 288 starts test players trained on the new 180M selection. They also cover an [optional comparison](../training/rev2-scaling.md) of Book on 30M distinct positions against Book trained three times on 10M positions. Both are 982,214-parameter, two-pass Echo players. To compare a larger run with the finished 10M Book, we need openings screened against **both** datasets. Keep the reserved match against the V1 release separate.

## Why reserve new lines before labeling?

We examined the [original selection](rev2-supply.md) for overlap with unplayed starts. The check compares each start and its immediate legal successors with each training board and its recorded legal successors. It ignores rights and checks all four placement symmetries. A shared board after one move can come from different original positions. Overlap alone does not show that a network memorized a test.

| Source | Unused candidate starts | No contact with the original 180M |
| --- | ---: | ---: |
| Realistic, named opening theory | 819 | 2 |
| Balanced candidates, before engine scoring | 1,160 | 740 |
| Chaotic, random legal moves | 164 | 138 |

Only two named lines survived. A comparison restricted to those lines would tell us little about play in established openings. Choose the three suites from the unused candidates first, then apply the [position filter](../../benchmarks/data/rev2_scale_pool.py) again. Exclude the new match starts and positions after ten plies, along with their possible successors. Keep 180M rows in the original source order by taking more eligible positions near the end. Check the final opening files directly against the new selection.

## What is fixed

The [frozen opening manifest](../../benchmarks/results/v63-scale-openings.json) covers **288 starts in 227 four-ply families**. Of the 1,160 additional policy lines, 182 met both balance thresholds. Under the branch and family rules the selector could fill 113 realistic slots, short of the 128 in the earlier study. We fixed all three new suites at 96 before playing the new models.

| Suite | Plies | Four-ply families | Largest family | Median absolute cp | Maximum absolute cp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Realistic | 10–24 | 35 | 6 | 40 | 109 |
| Balanced | 14 | 96 | 1 | 12 | 25 |
| Chaotic | 8 | 96 | 1 | 40.5 | 148 |

Both score columns describe the higher of the two search budgets. Realistic and chaotic starts had similar median advantages. The balanced set has a much tighter range.

The [independent check](../../benchmarks/results/v63-scale-opening-audit.json) reproduced all **576 engine scores**. It then checked the published starts and their legal replies against all 180,000,000 selected training boards and the successors encoded for them. It found **zero contacts** under the four placement symmetries. Earlier moves on a shared line or later transpositions can still coincide. The check applies to these training rows. Neither teacher's complete training history is known.

Use 96 starts per suite, with both colors for every seed pair. Each pair plays 576 direct games. Report all three scores separately. Score a draw as half a point and bound each game unfinished after 320 plies by zero and one. The analysis unit is the four-ply opening family. Bootstrap families within each suite, keeping all seeds and both colors together. A second seed replicates the training comparison on the same starts.

* **Realistic.** Use unplayed named lines from the [Lichess collection](opening-suites.md#what-is-in-each-suite). Require absolute Stockfish scores of at most 125 centipawns at both node budgets. Original theory can share earlier moves. Within the new sample keep distinct ten-ply branches and up to eight starts in each four-ply family.
* **Balanced.** The original named pool has few unused near-equal branches. Use the 1,160 ungraded lines left after drawing the [development book](../training/rev2-play.md) from the released Blunder policy. They reach 14 plies and use distinct four-ply families. Require at most 25 centipawns of advantage for either side at both budgets.
* **Chaotic.** Reuse previously evaluated but unplayed random lines after eight legal plies. Require at most 150 centipawns of advantage at both budgets. This suite measures adaptation to odd play.

Use Stockfish 19 with one thread, 16 MiB of hash and independent searches of 16,384 and 131,072 nodes. Recheck both scores for every selected start. The engine only grades the opening. The players see the actual board, use one network call and receive no evaluation. Starts cannot repeat a previously protected root. Exclude opening positions from ply six onward in the earlier three suites, development games and the V62 book pool. No four-ply family may span two of these new suites.

## Can we reuse these starts against the finished 10M Book?

The [10M check](../../benchmarks/results/v63-scale-reference.json) found **zero direct matches** between the 288 starting placements and training placements. However, 21 starts can be reached in one legal move from a training position. Another 62 have a legal reply that coincides with a training position or its successor. This broader screen leaves 205 starts, with most exclusions in established opening theory.

| Of 96 per suite | Start reached from training | Reply only | Clear of both | Also clear at ply ten or earlier endpoint |
| --- | ---: | ---: | ---: | ---: |
| Realistic | 20 | 45 | 31 | 3 |
| Balanced | 1 | 14 | 81 | 57 |
| Chaotic | 0 | 3 | 93 | 93 |

The last column repeats the same check ten plies from the initial board, or eight for chaotic openings. Only two realistic families remain under that stricter rule. Each column of retained counts uses the original file order. The [checker](../../benchmarks/data/rev2_scale_reference.py) finds candidate contacts by hash, rebuilds all 635 matching training rows with python-chess and verifies every classification against actual placements. It saves only counts and mask digests. The 635 rows include hits on earlier positions.

Keep the 288 for comparisons within the new data selection. Before preparing more labels, reserve a separate set of starts screened against the 10M training set and the intended large selection. If a new selection is needed, rebuild the index and repeat the checks before using any cached block. For exploratory matches on these 288 starts, report the 205-start sensitivity by suite. Never use that subset as a new independent confirmation after seeing the scores.

## How to judge the optional 30M comparison

Give each suite a third of the total score. The [scoring code](../../benchmarks/reporting/rev2_scale_score.py) draws 20,000 bootstrap samples. Sample whole families within each suite with replacement, retaining every start in a sampled family. Average the sampled starts within the suite. Carry both colors, both schedules and every training seed together. The resulting interval describes uncertainty over starts for these particular players.

The main comparison is the two finished 30M schedules head to head. A single seed provides a first estimate. Count an advantage as replicated only if the two-seed score reaches 55%, the 95% lower bound exceeds 50%, both individual seeds exceed 50% and the panels rule out meaningful losses. Use the least favorable result for each unfinished game. Report inconclusive results, including cases where both schedules improve against common opponents. These are distinct questions.

Use the [10M panels](../training/rev2-confirmation.md) again to detect losses. Require the lower end of each paired interval to stay within one percentage point on 8,192 puzzle lines and two points each on 1,024 winning and 1,024 drawn endings. These cases are familiar by now. This comparison informs the training budget. A later release decision needs independent tests.

## Reproduce on the SSD

Use the [confirmation environment](../training/rev2-confirmation.md#preview-the-decision) and the original 180M index. The [selector](../../benchmarks/data/rev2_scale_openings.py) uses fixed opening and engine digests. All raw openings and training indices stay on the SSD. These steps do not train a player.

```sh
PRIOR=a687e348a74788a8b1002b7e4b5fa861d548b75a690aba612506b791a9ca15ab
HOLDOUT="$W/v63/scale-holdout"
openings() {
    "$P" -B -m benchmarks.data.rev2_scale_openings --work "$W" "$@"
}
openings screen --selection "$PRIOR"
SCREEN=783d31b945a7fbe2146acdd44f20cd2cec35a21d425537cd4dca8e32707edc5e
openings freeze --selection "$PRIOR" --screen "$SCREEN"
```

Check the printed opening manifest digest. The next command writes a separate selection and accepts only the pinned files.

```sh
BOOKS=eefc83a5a3f94db30685b6cb8b28d960904576230f7221e998de208f6b7d8191
"$P" -B -m benchmarks.data.rev2_scale_pool --work "$W" --out "$HOLDOUT" \
    --holdout "${BOOKS:?use the frozen digest}"
INDEX=ee67b8376b95027c3fa1f6abdd7311309d9fce4efefe1fc458feac7d4ad519f1
test "$(shasum -a 256 "$HOLDOUT/summary.json" | cut -d ' ' -f 1)" = "$INDEX" || exit 1
openings check --selection "$INDEX" --screen "$SCREEN" --manifest "$BOOKS"
AUDIT=10574dae894b754a9cf89247e99b9cfc301fbb012a1df2fca8e0bd81b0cf75f9
test "$(shasum -a 256 "$W/v63/scale-openings/verified.json" | cut -d ' ' -f 1)" = "$AUDIT" || exit 1
"$P" -B -m benchmarks.data.rev2_scale_read --work "$W" --pool "$HOLDOUT" --summary-sha256 "$INDEX"
"$P" -B -m benchmarks.data.rev2_exposure --work "$W" --pool "$HOLDOUT" --selection "$INDEX"
"$P" -B -m benchmarks.data.rev2_scale_reference --work "$W"
```

Use this same directory and digest for label generation. Never combine blocks from the two indices. Generating a new index can move the boundaries of every later block.
