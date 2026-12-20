# Independent checks for Book at 10M, 30M and 60M

Reserve these cases for confirmation after choosing a recipe and a training budget on development games. Preparation and verification involved no student matches. The [two file hashes](../../benchmarks/results/v64-holdout.json) pin the case manifest and its verification receipt. All positions, histories and reference lines stay on the SSD.

The [previous opening check](rev2-scale-openings.md) found a training contact within one move of 83 of 288 starts when compared with the original 10M fits. The new set checks both the original 10M and the full [180M selection](rev2-supply.md), including every planned 10M, 30M and 60M prefix. The training index and teacher caches are unchanged.

## What to play

| Suite | Independent starts | Opening plies | Median absolute cp | Max absolute cp |
| --- | ---: | ---: | ---: | ---: |
| Realistic | 87 | 18–19 | 41 | 117 |
| Balanced | 101 | 18 | 11 | 25 |
| Chaotic | 100 | 8 | 52 | 149 |

Use both colors on each start for **576 games per model pair**. All 288 positions after four plies are distinct under the placement symmetries. Each suite receives a third of the match weight. Pooling all 576 games equally would give the larger suites more influence.

* **Realistic** starts use a complete named [Lichess opening](opening-suites.md) followed by an engine continuation. The named portions range from four to eleven plies. Only 32 reach six plies or more. The family exclusions leave many less common systems. This suite measures adaptation after a named opening and does not estimate the frequency of established theory in human games.
* **Balanced** positions begin with three plies from the same source and a legal fourth move outside the named and protected families. They use a separate engine continuation. Both final evaluations must fall within 25 centipawns of equality.
* **Chaotic** starts use eight uniformly sampled legal plies. The wider 150-centipawn limit keeps the openings unusual while removing severe imbalances.

For the first two suites, sample among Stockfish 19’s top three continuations within 40 centipawns of the best at 2,048 nodes. Grade all three with separate cold searches at 16,384 and 131,072 nodes, one thread and 16 MiB of hash. Require the limit at both budgets, including 125 centipawns for realistic positions. The table shows the deeper grades. These two searches use the same engine. Players receive only the opening histories.

The [selector](../../benchmarks/data/v64_holdout_openings.py) excludes earlier development families before generating candidates. These include V61 development and its three suites, V62 and V63 screens, V63 scale openings, all 1,792 extra candidates, the teacher and forecast development panels, and older public books. The V1 release comparison remains sealed. Its protected placements enter the check without reading the reserved histories. The [allocation](../../benchmarks/data/v64_holdout.py) takes one start per family, up to 96 realistic positions, then half the remaining slots rounded up for balanced positions and the rest for chaotic positions. The supply of distinct families determines the counts.

## Tactical and endgame checks

The [panel builder](../../benchmarks/data/v64_holdout_panels.py) uses a previously unused local segment of the [Lichess puzzle database](https://database.lichess.org/#puzzles). Skipping the V45 boundary row gives 44,770 complete source rows. Every selected line has at least two solver moves, at least 50 attempts, popularity of at least 80 and rating deviation at most 100. We excluded earlier puzzle IDs and known source games. The 8,192 selected lines come from different games. Their rating groups below 1700, 1700–1999, 2000–2299 and 2300 or higher contain 3,072, 2,048, 2,048 and 1,024 cases respectively. Each group has equal numbers of White and Black solvers. The mix differs from V61. Regrade both players on these same cases.

The lines contain **21,322 solver decisions**. A solve requires every solver decision on the reference path. Accept every immediate checkmate at the last turn. There are 102 lines with multiple such mates. Exclude lines with an earlier alternative mate. The check confirms legality. Other winning continuations may exist. Older sources sometimes lack game IDs, so common ancestry can remain.

The 2,048 fresh Syzygy cases have four pieces, a fresh draw clock and at least one move that worsens the theoretical result. There is no immediate capture, promotion or mate. Use 256 wins each in KQvKR, KNPvK, KRvKP and KBvKP, plus 256 draws each in KRvKR, KRvKP, KRvKN and KRvKB. The first screen left only 109 of 1,536 drawn KRvKP candidates. We expanded that pool to 6,144 while retaining identical exclusion rules. This left 473 eligible roots. Play to termination with the seeded tablebase defender from [Rev 2](../../benchmarks/evaluation/rev2_guardrails.py). A win must be converted. A draw must be held or improved. Reject an incomplete panel.

## What the overlap check covers

The [scanner](../../benchmarks/data/v64_holdout_scan.py) expands every match and endgame root, each puzzle position from before setup through its final leaf, and all immediate legal children of those boards. It checks the training roots and their recorded children in both archives. The training move encoding represents promotions by the queen. File reflection and color exchange with rank reflection give four orientations. Ignore castling rights, the side to move, clocks and en passant when comparing placements. Cases cannot share a placement across these expanded sets.

Verification reproduced all 576 opening grades and 2,048 tablebase classifications. The repeated scan found **zero contacts** with either training archive across 1,311,380 placements including repeats. A separate check encoded each position from FEN and recovered the same 1,268,225 unique placement hashes.

The earlier ten-ply checkpoint on 70 realistic and 57 balanced histories touched the union of earlier panels and training neighborhoods. Those supplied moves precede the first scored decision. No claim extends to every earlier prefix, deeper transposition, later endgame continuation or a teacher's training history.

For additional training, use `families.json` to exclude the 2,024 candidate family hashes at ply four. Check every new training decision against `placements.bin`, a sorted sequence of 1,268,225 raw 32-byte SHA-256 digests of the canonical 64-byte placement. These are the same keys used by [the RL pilot](../../benchmarks/data/v64_rl.py). Audit any added training sources separately before making a confirmation claim.

## Grading plan

Lock one primary comparison, both training seed pairs and the evaluation budget before grading. To isolate the effect of scale, use the new 10M schedule from the same training prefix as the baseline. A comparison to the historic 10M also changes the training rows. Keep the separate V1 release study closed.

Use [the pinned input loader](../../benchmarks/evaluation/v64_holdout.py) for the three match files and the two panels. Play greedily with one call per move. Score draws as half. Bound each unfinished game after 320 plies by zero and one. Pass per-opening bounds averaged over colors to [the stratified scorer](../../benchmarks/reporting/rev2_scale_score.py). Keep seeds and both colors together in 20,000 family resamples within each suite. Report the separate scores and the equally weighted mean. Differences between suites include the effect of their different starting depths.

Require at least 55% against the matched reference even under the lower unfinished-game bound, a 95% lower endpoint above 50% and a positive score margin for each seed pair. Repeat with a second independent training seed. Pair puzzle and ending results by case. Require the lower endpoint of each paired change to clear −1 percentage point on complete lines and −2 points each on conversions and draws held. These intervals condition on the trained players. Report results against L1-long and Pawn separately. A scale comparison alone cannot establish an advantage over L1-long.

## Reproduce locally

Use the existing Mac checkout, pinned local data, Stockfish 19, C compiler and Zstandard. The build reuses identical completed grading blocks. Verification repeats all selected engine scores and tablebase checks and rescans the full archives. Neither stage plays any games.

```sh
W="$PWD/../work"
P="$W/.venv/bin/python"
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TMPDIR="$W/v64/holdout"
export CLANG_MODULE_CACHE_PATH="$TMPDIR/clang-cache"
mkdir -p "$TMPDIR"
nice -n 15 "$P" -B -m benchmarks.data.v64_holdout --work "$W" build
PIN=$("$P" -B -c 'import json; print(json.load(open("benchmarks/results/v64-holdout.json"))["manifest"])')
nice -n 15 "$P" -B -m benchmarks.data.v64_holdout --work "$W" verify --manifest "$PIN"
```

Compare both printed digests to the published hashes. A `STOP` file in `v63/control`, `v64` or `v64/holdout` interrupts the corresponding work between batches. Leave the tests sealed until the comparison is fixed.
