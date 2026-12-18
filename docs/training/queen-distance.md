# Does learning mate distance improve queen endings?

## Protocol locked before grading

Use released Blunder (469,142 weights) and Book (982,214 weights) as separate frozen parents. On each size use shuffles 6321 and 6322, one epoch, batch 32, Adam at 0.00003, legal-policy KL of weight one against the parent, and 128 updates. Each fit gets 4,096 visits. The first seven slots in each group of eight draw from the same ordinary archive sample across arms. Use the first screened ordinary rows with more than four pieces in V61 shard 00, as in the previous finish experiment.

The experimental eighth slot samples a queen versus a bare king, with the queen side to move. Generate 512 symmetry-distinct legal winning placements. Draw equal numbers with and without an available immediate stalemate. Require at least one strictly slower winning alternative in both halves. Sample the queen side's king, queen and opposing king independently subject to legality, favoring defending kings on the edge as in the previous generator. Exclude the previous finish training cases, its development roots and the earlier mask and replay exclusions. Fresh samples have no ongoing draw claim. Use no external data.

Compare four eighth-slot signals, keeping orders, boards and parent anchors matched wherever the arm uses endings.

| Arm | Eighth-slot target |
| --- | --- |
| Ordinary | Another ordinary archive example |
| WDL | All moves that preserve the theoretical win |
| Distance | All moves that minimize worst-case plies to checkmate |
| Random winning subset | Uniformly sample as many WDL-winning moves as the distance target contains, without replacement |

Distance uses exact retrograde analysis for both sides in KQvK; a queen capture, stalemate or dead position draws. Check all solved table states against local Syzygy WDL and verify the minimax recurrence. All three endgame arms maximize total policy probability of their target moves. Use the existing two-pass, one-call inference policy.

Generate the following independent development samples before fitting. Diagnose move choices on 256 separate winning KQvK positions with the same trap/no-trap balance. Evaluate full games from fresh pawn-side-to-move positions, with the pawn initially on its fifth or sixth rank. Use 128 wins and 64 draws in KPvK, and 64 wins and 32 draws in KBPvK as a material-transfer check. Mask all these root placements out of the experimental training set. Check for training-family transpositions after promotion. Historical release pretraining overlap is unknown.

**Primary outcome** is the percentage of the 128 KPvK wins converted against the seeded Syzygy WDL-preserving defender. Allow 240 plies and immediate draw claims. Compare distance with WDL, ordinary and the equally sparse random control. Average the two shuffles on each start and bootstrap whole starts. Report both orders, drawings saved, KBPvK transfer, exact shortest-mate choices, WDL blunders and capped games. The held-out move test and conversion games measure different outcomes.

For each size, run paired unrestricted games on the existing unsealed V63 screen book if distance improves mean KPvK conversion against both WDL and ordinary by at least four percentage points, beats both on each shuffle, and saves at least as many KPvK draws on average as ordinary. Compare distance with both controls and the frozen parent over both shuffles. Use both colors, 320 plies and four-ply family intervals. The advancement rule selects an exploratory screen. A positive result still needs fresh confirmation. Keep all fits and games on one low-priority CPU lane; the V63 STOP file pauses the work.

## Reproduce locally

From the repo checkout, generate the exact table and all three samples once into a fresh data directory. The SSD trial uses the path below. The normal study fits both sizes before grading either.

```sh
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=../work/.venv/bin/python
trial=../work/v63/finish/distance
nice -n 15 "$py" -B -m benchmarks.data.queen_trial --work ../work --out "$trial/data"
for size in blunder book; do
  nice -n 15 "$py" -B -m benchmarks.training.queen_trial --work ../work \
    --data "$trial/data" --out "$trial/runs" --size "$size" --execute || exit 1
done
for size in blunder book; do
  nice -n 15 "$py" -B -m benchmarks.evaluation.queen_trial --work ../work \
    --root "$trial" --size "$size" || exit 1
done
for size in blunder book; do
  nice -n 15 "$py" -B -m benchmarks.evaluation.queen_trial --work ../work \
    --root "$trial" --size "$size" --screen || exit 1
done
```

The training command defaults to printing the budget; `--execute` starts the fits. Rerunning an interrupted fit starts its unfinished 128-update epoch from the frozen release. Completed fits and completed grading files are verified and reused. Remove a deliberate `work/v63/control/STOP` only when resuming the study.
