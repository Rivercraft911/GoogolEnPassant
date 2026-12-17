# Who teaches the player?

This is the v4 peer experiment. See [the 10M training run](scaling.md) for the subsequent comparison of architectures and optimizers.

A policy is a probability for each move. A value is one number for how promising the position looks. During training the player makes a prediction, measures its error against a target and changes its weights to reduce that error. **Where the target comes from is the experiment.**

```mermaid
flowchart TD
  V3["Earlier player"] --> E["Engine preferences on 1,048,576 fresh positions"]
  E --> A["401"]
  E --> B["503"]
  E --> C["607"]
  A --> P["Average A and B on 262,144 other boards"]
  B --> P
  P --> H["Train C's peer module"]
  C --> H
  C --> T["Separately train C's shared tactical module"]
  R["Rules on a subset of the first pool"] --> T
  C --> Q["Compare on the same unseen positions"]
  H --> Q
  T --> Q
```

The diagram shows player 607 learning. Each player takes that role once.

## 1. Learn the game from a teacher

All three players start with the **same v3 weights** and see the same million positions in different orders. Each uses a single pass with AdamW, 4,096 updates, batches of 256, peak learning rate 0.0006, 128 warmup steps and gradient clipping at 1. The last quarter decays to a tenth of the peak rate.

The v3 checkpoint already carries 655,360 Lichess lessons plus 16,384 [Leela policy and value examples](https://huggingface.co/datasets/NightWinkle/lc0-kovax-distill/tree/9bb6a10f5863559d892ea9771dfb3a609b34dd88). The earlier training mixed 262,144 Lichess positions with Leela, continued on another 65,536, then added 327,680 in v3. This lineage matters when comparing the run with training from scratch.

The engine scores up to five candidate moves. Apply softmax to their mover scores at temperature 0.02. Other legal moves receive zero target mass. The best recorded score also teaches the value prediction. The training loss adds policy cross-entropy to half the binary cross-entropy for value. A missing engine score can hide a good move.

## 2. Turn the students into teachers

Freeze all three. On a disjoint pool of board positions, the only inputs are the current board and legal moves. If 401 gives a move 80% and 503 gives it 30%, the target for 607 is 55%. Repeat for every legal move, including the less popular ones.

The student learns a correction to its own move scores through a small network that rereads the board twice. Only this new module changes. Each student gets 1,024 updates of 256 positions, with a peak learning rate of 0.0006. Batches shuffle within randomly ordered shards. There are **no new engine labels, tactical rewards, game outcomes or searches** in this stage.

These teachers stay fixed. The three students inherit the original engine preferences, geometry and selection of positions. If everyone overlooks the same reply, averaging gives them no reason to change their minds.

## 3. Run one deliberately guided comparison

Start again from each frozen base. Generate exact answers with the rules of chess for the first 262,144 training positions. For every candidate, did we give check, did we mate, or could the opponent mate immediately? One state supports all three predictions.

A training pass samples 196,608 ordinary positions, 32,768 positions with both dangerous and safe options and 32,768 with a mating move. The last two draws allow repeats. Optimize for 2,048 batches of 128 at peak learning rate 0.0015. Positive examples weigh 25× for mate, 5× for danger and 3× for check. The check loss has a further multiplier of 0.35. [The adjustment rule](../../src/gep/training/tactics.py) uses two outputs at play time. These choices add chess knowledge by design.

## 4. Test the idea

Set the tactical threshold on the calibration split. Keep player 401 as the preselected example. Report all three seeds on a fresh test split, then retire it. Compare the predictions of the two teachers directly with what the student learned. Count both fixes and regressions. [Results and scoring rules](../../benchmarks/results/v4.md)

### Where the Bitter Lesson fits

[Sutton](https://www.cs.utexas.edu/~eunsol/courses/data/bitter_lesson.pdf) argues for general methods that keep benefiting from more computation. That makes **self-play with feedback** especially interesting. Simply copying moves that the players generated would recycle their preferences.

A next experiment could take a position where two players disagree, try both candidate moves and let the players finish each continuation several times. Rotate opponents and colors, record wins, draws and losses, and train a small student on the resulting preferences. Allocate a matched amount of compute to pure peer learning and to ordinary training. Use a fresh, broad test to check whether better feedback helped outside the disputed positions. This experiment has yet to run.

## Run it

Use the [setup instructions](../../README.md) and [prepare the archives](../datasets/data.md). Pick an SSD path for `D`. The original data and checkpoints are kept outside the checkout. The commands below show the v4 layout. Omit `--start` to train from a random initialization, which changes the experiment. For a quick run use a dataset size divisible by 256.

```sh
D="/path/to/ssd/experiment"
R="$D/runs"
python -m gep.training.train --data "$D"/scale/part{0,1,2,3}.npz \
  --start "$D/v3.safetensors" --seeds 401 503 607 --out "$R"

python -m gep.training.peer --data "$D/peers/unlabeled.npz" \
  --bases "$R"/base-{401,503,607}-q4.safetensors --out "$R/exchange"
```

The peer cache needs about 10 GB for this run. Hold the seed order fixed. The peer command resumes complete cache shards and verified students. The other trainers expect fresh output paths. Use Bash or Zsh for brace expansion.

For the optional tactical comparison, create the training and evaluation masks with the simulator. Use a separate mask file for each archive.

```sh
python -m gep.data.simulate "$D/scale/part0.npz" "$R/labels.npz"
for split in calibration test
do
  python -m gep.data.simulate "$D/evaldata/$split.npz" "$R/${split}_masks.npz"
done
for seed in 401 503 607
do
  python -m gep.training.tactics --base "$R/base-$seed-q4.safetensors" \
    --data "$D/scale/part0.npz" --labels "$R/labels.npz" --seed "$seed" --out "$R"
  gep-evaluate --base "$R/base-$seed-q4.safetensors" --dual "$R/dual-$seed.safetensors" \
    --data "$D/evaldata/calibration.npz" --labels "$R/calibration_masks.npz" \
    --calibrate --out "$R/cut-$seed.json"
done
```

Example evaluation after freezing the models and settings

```sh
gep-evaluate --base "$R/base-401-q4.safetensors" --peer "$R/exchange/peer-401.safetensors" \
  --data "$D/evaldata/test.npz" --labels "$R/test_masks.npz"
gep-puzzles "$R/base-401-q4.safetensors" "$D/puzzles.csv" --peer "$R/exchange/peer-401.safetensors"
```

Omit `--peer` for the base player. For the tactical player replace it with `--dual "$R/dual-401.safetensors" --threshold 3` using that run’s calibration choice. A failed calibration disqualifies a player for promotion. Its diagnostic results are still worth reporting.

[Back to training](../README.md#training)
