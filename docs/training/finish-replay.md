# Learning to finish after promotion

On the V61 development endgames, the 5M blend chose stalemate on 47 of 267 post-promotion decisions where it still had a tablebase win and at least one legal stalemate. The 61M Blunder release chose stalemate on 39 of 277 such decisions on the same starting book. The two policies reached different boards. Only four eventual draws for each policy involved an earlier missed immediate mate after promotion. The [V61 finish audit](../results/rev2-first-seed.md) describes the whole games. The earlier [44,855-board endgame update](../results/rev2-consequences.md) required a pawn in every training position.

## Matched trial

Use the released Blunder and Book as separate parents. Each seed shuffles one fixed dataset and makes one pass of 128 Adam updates at batch 32 and rate 0.00003. Every batch includes 28 shared ordinary archive examples. The four remaining slots determine the arm.

| Arm | Four additional examples per batch |
| --- | --- |
| Ordinary replay | Ordinary archive move targets |
| Finish | Post-promotion positions with exact sets of target moves |
| Shuffled | Identical post-promotion positions, with the same number of targets reassigned among legal moves on each board |

Each update minimizes the mean policy loss plus forward KL from the frozen parent's legal policy on the same inputs. The ordinary loss uses archive cross-entropy. The endgame loss maximizes total probability on the target set. All arms use the same parameterization and one-call greedy policy at play time. The two shuffles start from the same release weights, so they measure order sensitivity.

The 512 synthetic positions have a queen versus a bare king, with or without a bishop alongside the queen. Half have immediate mate. The others admit a stalemate and a quiet or checking alternative that keeps the tablebase win. Rules label every immediate mate. Syzygy labels every win-preserving alternative on the trap boards. These positions emphasize avoiding decisive errors. They give no distance-to-mate signal on the trap boards.

## Local commands

From the repo checkout, run the generator once into a fresh directory. The dataset prepared for this experiment already exists under the default path shown below. The generator uses local table files, placement exclusion masks, and previous unsealed development lines.

```sh
export PYTHONPATH="src:."
py=../work/.venv/bin/python
finish=../work/v63/finish
"$py" -B -m benchmarks.data.finish_positions --work ../work --out "$finish/data"
```

Omitting `--execute` prints the training budget. The following commands run all three fits and grade complete games for each shuffle. Each completed fit is independently reusable. A `STOP` file in the runs directory stops further optimization at the next batch boundary.

```sh
for size in blunder book; do
  "$py" -B -m benchmarks.training.finish_replay --work ../work --size "$size" \
    --data "$finish/data" --out "$finish/runs" --seeds 6311 6312 --execute || break
  "$py" -B -m benchmarks.evaluation.finish_conversion --work ../work --size "$size" \
    --data "$finish/data" --runs "$finish/runs" --out "$finish/grade-$size" --seeds 6311 6312 || break
done
```

Each player starts on the pawn side before promotion on 64 wins and 64 draws. Pawns begin on their fifth or sixth rank. Half the starts in each WDL stratum have a bishop. A seeded tablebase opponent defends, players choose every move, and the actual history determines draw claims. An unfinished game at 240 plies counts as a failed conversion or save. Compare finish against frozen, ordinary and shuffled on the same starts. The win and draw reports average the paired shuffles before resampling starts. The exposure files also count games that visited a training placement family after promotion. Late transpositions and overlap with historical pretraining remain possible.

The full-game result is the primary measure. A lower rate of choosing stalemate can coexist with more repetitions, queen losses or missed conversions. Check ordinary unrestricted games for regressions. For example, run the following from both seeds and both sizes using the public development book.

```sh
for size in blunder book; do
  for seed in 6311 6312; do
    "$py" -B -m benchmarks.evaluation.rev2_matches \
      --candidate "$finish/runs/$size-finish-$seed/model.safetensors" \
      --opponent "$finish/runs/$size-ordinary-$seed/model.safetensors" \
      --openings ../work/v61/openings/dev.json --out "$finish/ordinary-$size-$seed" || exit 1
  done
done
```

The tablebase covers every legal move in the training endings, including alternatives that an archive might leave unscored. Better finishing here needs separate evidence of transfer to ordinary middlegame blunders.
