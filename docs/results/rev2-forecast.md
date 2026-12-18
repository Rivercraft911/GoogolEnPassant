# V63. Does forecasting the board after a reply improve play?

**Leave this update out of the scaling trial.** Both students predicted changes in the value network’s hidden features more accurately after a tenfold learning-rate increase. In unrestricted games against their original releases, Blunder scored 50.00% and Book scored 49.35% at the higher rate.

[Study design](../training/rev2-hybrid.md) · [Per-shuffle results and hashes](../../benchmarks/results/v63-forecast.json) · [Forecast model](../../benchmarks/models/future_value.py)

## Play against three controls

We started with released Blunder (469,142 weights, 61M boards) or Book (982,214 weights, 30M boards). Each of 4,091 decisions had two proposed moves, each played against two opponents. Branches that ended within two plies supplied exact game points. The scalar control learns the expected change in game points. The feature model also predicts the change in 32 value features remaining after removing the direction used to score the board. The shuffled control scrambles those features among proposals with the same material group and number of nonterminal branches, keeping the scalar target intact.

We updated only the move judge and a temporary 32 × 32 projection. All updates used one pass of FP32 Adam, batch 64, 64 steps and a forward KL penalty of weight one from the parent policy. The exported player folds the correction into its existing weights. It picks the top legal move with one network call, queen promotions and no search.

Each cell shows the feature model’s score in percent and its paired 95% interval. The retry reused the same data and openings after we saw the original results.

| Player | Adam rate | vs scalar | vs shuffled | vs frozen parent |
| --- | ---: | ---: | ---: | ---: |
| Blunder | 0.00003 | 48.31 (46.47–50.16) | 50.13 (48.70–51.48) | 50.39 (47.73–53.47) |
| Book | 0.00003 | 49.87 (49.14–50.32) | 50.00 (49.25–50.54) | 50.13 (48.38–51.48) |
| Blunder | 0.0003 | 51.43 (49.22–53.88) | 51.69 (48.46–54.80) | 50.00 (47.03–52.85) |
| Book | 0.0003 | 50.65 (47.94–53.24) | 50.26 (47.78–52.36) | 49.35 (46.54–51.48) |

All 4,608 games finished. Each matchup used 96 development openings, both colors and shuffles 6331 and 6332. Draws earned half a point. We averaged colors and shuffles within each opening, then resampled the 49 groups sharing four-ply positions 20,000 times. All 12 intervals include 50%. They measure opening uncertainty for these fitted players. Both shuffles share one parent at each size.

## Was the first update too small?

On 512 separate decisions, the original feature update changed Blunder’s favorite move on **4 and 5** boards across the two shuffles. Book changed **none**. The retry changed **11 and 12** for Blunder and **3 and 3** for Book. Even at the higher rate, fewer than 2.4% of choices changed in any fit.

The retry reduced mean squared feature error relative to the shuffled control for Blunder (0.7380 vs 0.7546) and Book (0.6051 vs 0.6104). Its mean squared error predicting points was higher than the scalar control’s for both Blunder (0.00746 vs 0.00741) and Book (0.00866 vs 0.00819). The feature loss can influence the policy through shared weights during training. At play time, the scorer uses only the folded scalar correction.

The table shows feature minus scalar on familiar panels, averaged over shuffles. Intervals resample paired cases. Lower loss is better on the 8,192 ordinary V59 boards. Higher counts are better on complete public puzzles and V60 extra wins.

| Player | Adam rate | Change in loss, nats | Solutions / 10,000 (95%) | Conversions / 256 (95%) |
| --- | ---: | ---: | ---: | ---: |
| Blunder | 0.00003 | +0.000007 | +6.5 (−3.5 to +17) | −1 (−5 to +2) |
| Book | 0.00003 | −0.000006 | +1.5 (0 to +4) | 0 (0 to 0) |
| Blunder | 0.0003 | +0.000617 | +7 (−11.5 to +25.5) | −0.5 (−7 to +6) |
| Book | 0.0003 | +0.000337 | +1.5 (−10.5 to +13.5) | +2 (−2.5 to +7) |

All feature and scalar fits held all 256 drawn starts against seeded Syzygy replies. This panel could not distinguish their defense. The 24 CPU fits spent a combined 166 seconds on updates, excluding the existing continuations, target preparation and evaluation.

**Best follow-up.** Before training again, select decisions where the frozen parent gives its two favorite moves nearly equal scores. Set that threshold before seeing the outcomes. On fresh games, compare the parent’s favorite with the choice made by the observed two-ply values. Grade both moves using independent finishes against a different rival. If that advantage survives, train directly on the difference between moves and repeat the shuffled control. The [earlier consequence study](rev2-consequences.md) found only a small gain even with four samples.

## Reproduce locally

Use the [SSD environment](../training/rev2-hybrid.md#offline-reproduction) with the existing forecast panels. Run from the repository root. The second block reproduces the retry with separate outputs. Each fit starts from the release. These commands fit players and play development games on CPU.

```sh
export PYTHONPATH="$PWD/src:$PWD"
P=../work/.venv/bin/python
for size in blunder book
do
    for step in fit matches
    do
        "$P" -B -m benchmarks.training.rev2_study --work ../work --size "$size" \
            --study forecast --execute "$step"
    done
done
```

```sh
for size in blunder book
do
    "$P" -B - "$size" <<'PY'
from pathlib import Path
import sys
from benchmarks.training.rev2_study import prepare, train, play, save

work = Path("../work").resolve()
size = sys.argv[1]
info, _, rivals, screen = prepare(work, "forecast", size)
info["rate"] = .0003
root = work / "v63/dose"
models = root / "models"
folder = root / size
folder.mkdir(parents=True, exist_ok=True)

def check():
    stops = [work / v / "control/STOP" for v in ("v27", "v61", "v62", "v63")]
    if any(p.exists() for p in (*stops, root / "STOP")):
        raise InterruptedError

check()
save(folder / "request.json", info)
train(work, info, models, rivals, check)
check()
play(work, info, models, rivals, screen, folder, check)
PY
done
```

Run the [paired diagnostics](../../benchmarks/evaluation/rev2_dev_checks.py) for each rate and size.

```sh
for M in ../work/v63/studies/forecast ../work/v63/dose/models
do
    for size in blunder book
    do
        "$P" -B -m benchmarks.evaluation.rev2_dev_checks --work ../work \
            --candidate "$M/$size-features-6331" "$M/$size-features-6332" \
            --reference "$M/$size-scalar-6331" "$M/$size-scalar-6332" \
            --out "$M/check-$size"
    done
done
```
