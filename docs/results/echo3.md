# V60. Does the move change the forecast?

**The final game result taught Echo 3 to predict outcomes. We still have little evidence it learned to distinguish the consequences of different moves.** Blunder remains the small release player.

[Protocol fixed before training](../training/echo3.md) · [Model](../../benchmarks/models/echo3.py) · [Trainer](../../benchmarks/training/echo3.py) · [Measurements](../../benchmarks/results/v60-outcomes.json)

## Complete games

All three students started at Blunder, a 469,142-weight Echo trained on 61M engine-labeled positions. Echo 3 has 470,700 weights. The new move scorer carries a 16-number state through two board passes and predicts loss, draw and win for every legal choice. It sees promotion type, repetition count and the halfmove clock. All choices share a single forward pass. No search or engine labels entered this update.

We sampled 256 games locally. The one that reached the 320-ply cap supplied no training or development labels. After splitting by opening, the 207 training games supplied 21,539 decisions, including 6,645 with at most twelve pieces and 503 with a promotion available. Each student updated all weights for 169 steps, including a final batch of 35. We kept 48 games from 24 other opening families for grading. None of their 5,214 decision placements overlapped the training trajectories under the symmetry check.

| Player | Played-move loss ↓ | Loss at ≤12 pieces ↓ | Changed choices / 5,214 | Wins / draws / losses against Book | Match score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blunder | — | — | 0 | 24 / 71 / 33 | 46.48% |
| Recurrent | 1.06888 | 1.05462 | 219 | 34 / 66 / 28 | 52.34% |
| Reset after first pass | 1.06969 | 1.05658 | 217 | 32 / 68 / 28 | 51.56% |
| Shuffled results | 1.11519 | 1.13983 | 434 | 25 / 65 / 38 | 44.92% |

Loss is three-class cross-entropy in nats for the outcome of the move actually played. The initial Echo 3 head gave each outcome equal probability, for a loss of 1.09861. Blunder has no such head. The shuffled control permuted whole game results, changing 13,393 training labels. Reset kept both board passes and discarded only the first move state.

The [paired matches](../../benchmarks/evaluation/echo3.py) used greedy moves against release Book (982,214 weights, 30M training boards) from 64 reserved V14 openings in both colors. We replayed all 512 games to verify their results. Recurrent gained 5.86 percentage points over Blunder (95% interval 0.00 to 11.72) and 0.78 over Reset (−2.34 to 4.30). The matches cannot establish a strength gain. These historical openings were held out of V60 self-play. They can share earlier pretraining positions or later transpositions.

## Did the network learn which move mattered?

Recurrent reduced outcome loss by 0.04631 nats against shuffled labels (95% interval 0.01425 to 0.07798). Carrying the state between passes saved only 0.00081 against Reset (0.00050 to 0.00112).

**A follow-up check isolated the information supplied by the played move.** For each held-out board, [average the predictions](../../benchmarks/reporting/echo3.py) for all legal moves using their original sampling probabilities. That gives a forecast before the player chooses. Revealing the sampled move made the recurrent forecast 0.00030 nats worse on average (−0.00023 to 0.00087). This small comparison leaves the direction uncertain. A model can predict that a position is winning while struggling to say which move keeps the win.

Intervals use 20,000 bootstrap draws of whole opening families, preserving both games and all decisions together. One seed and one pretrained parent leave training variability unmeasured.

## Can it finish a win?

We played [four-piece endings](../../benchmarks/evaluation/echo3_endgames.py) to termination. Each panel has equal numbers of won and drawn starts in knight versus pawn and bishop plus pawn versus king. Only the opponent consults Syzygy. It chooses among moves preserving the best tablebase result, with seeded tie breaks. The referee claims available draws. These tables assume fresh clocks and give no preference to faster wins, so a defense can save a draw after an error.

| Player | Pilot wins converted / 64 | Follow-up wins converted / 256 | Follow-up draws saved / 256 |
| --- | ---: | ---: | ---: |
| Blunder | 40 | 187 | 256 |
| Recurrent | 45 | 184 | 256 |
| Reset | 43 | 185 | 256 |
| Shuffled | 41 | 175 | 256 |

After seeing the five extra wins in the pilot, we checked the same checkpoints on 512 other starts with a new reply seed. We removed reflections and color reversals of pilot starts. Both panels excluded training trajectory placements. On the follow-up, Recurrent converted 13 wins Blunder missed and missed 16 that Blunder converted. All 2,048 follow-up games replayed to the recorded result. The initial gain did not replicate.

**Next test.** During training, sample two plausible moves from one position and continue both against the same pool of frozen opponents. Repeat each continuation to estimate outcome noise. Compare the predicted difference between the two moves against independent continuations and a control with the two targets swapped. Keep play search-free and require new paired games before changing the release.

## Reproduce locally

From the checkout on the original SSD, use the project environment and a new output path. The two opening partitions and the checkpoints carry file digests. Keep each student beside its matching JSON, which selects the correct recurrence mode.

```sh
export PYTHONPATH="$PWD/src:$PWD" TMPDIR="$PWD/../work/tmp" XDG_CACHE_HOME="$PWD/../work/cache"
export PYTHONHASHSEED=7 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=../work/.venv/bin/python
P=../releases/v1.0.0/blunder.safetensors
D=../work/v60-repeat
$PY -B -m benchmarks.selfplay.echo3 --parent "$P" --openings ../work/v14/arena/book.json --out "$D/play"
$PY -B -m benchmarks.training.echo3 --parent "$P" --play "$D/play" --out "$D/fit"
$PY -B -m benchmarks.reporting.echo3 --play "$D/play" --runs "$D/fit" --out "$D/diagnostic.json"
$PY -B -m benchmarks.evaluation.echo3 --parent "$P" --opponent ../releases/v1.0.0/book.safetensors \
  --play "$D/play" --runs "$D/fit" --out "$D/matches"
$PY -B -m benchmarks.evaluation.echo3_endgames --parent "$P" --runs "$D/fit" \
  --positions ../work/v46/diagnostic.jsonl --tables ../work/v46/tables --out "$D/endgames"
$PY -B -m benchmarks.evaluation.echo3_endgames --parent "$P" --runs "$D/fit" \
  --positions ../work/v46/diagnostic.jsonl --tables ../work/v46/tables --out "$D/extra" \
  --seed 6002 --per-group 128 --exclude "$D/endgames/starts.json"
```
