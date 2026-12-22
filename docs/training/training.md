# Who teaches the player?

**Current Book training.** The [180M run](v65.md) uses the original
Echo architecture. L1-long supplies 80% of the policy target and the
archive supplies 20%. The value target still comes from the archive.
This recipe passed the [independent 10M tests](../results/rev2-confirmation.md).
See the [training guide](README.md) for current commands and comparisons.

## Release training

**The released players learned from engine scores.** [Blunder, Book and Holy Hell](model-family.md) all use Echo. They rank legal moves directly. Training uses two predictions from the same board.

- **Policy** gives each legal move a probability. We turn the recorded engine scores into probabilities with a softmax at temperature 0.02. An unscored move gets zero target probability, even if it might be good.
- **Value** estimates the mover’s chances. Its target is the highest recorded score for that position.

The [training loss](../../src/gep/training/scale_core.py) adds move cross-entropy to half the binary cross-entropy for value. A lower loss means a closer fit to the labels. We also check moves with Stockfish and play games because the [archive](../datasets/quality.md) often scores just one move.

## Echo 3 and complete games

[V60](../results/echo3.md) updates the entire small player using the result of each game from the mover’s perspective. It predicts the outcome of the played move, learns a board value and keeps its policy close to Blunder’s. See the [comparison design](echo3.md) and [training objective](../../benchmarks/training/outcome_loss.py).

## Echo 2 experiments

[Echo 2](../results/echo2.md) compares each legal move with its rivals. Its 469,398 weights include 256 new ones. We trained it from scratch with **80% L1-long probabilities and 20% archive probabilities** for the policy. The larger teacher gives feedback even on moves the archive missed. The value target stayed the same.

In [V59](../results/echo2-speed.md#v59-does-replay-help-at-one-million-positions), three pairs trained on the same million positions. Starting with one pass through the board and revisiting 187,500 positions saved 5.7% of update time. It increased move loss on all three seeds across 8,192 separate boards. We kept two passes throughout as the baseline and skipped the four-hour run. Both schedules used Echo 2. This test cannot tell us whether Echo 2 beats the release.

## Earlier tests of peer learning and self-play

In [V4](../../benchmarks/results/v4.md), a player learned to mimic two frozen peers. If they gave a move 80% and 30%, its target was 55%. This slightly improved the fit to the engine’s probabilities but cost 19 correct top choices per seed on average across 32,768 test boards. A separate tactical module found more mates but failed the overall loss check.

[Self-play trials](../results/outcome-pilot.md) instead rewarded the final game result. A later mistake can make a good first move look bad. [Follow-up experiments](../results/refinements.md) measured how much of that feedback a player could use. The [study guide](study.md) covers the research behind these ideas.

## Run it

These commands reproduce the **V4 peer experiment**. For Echo 2 use the [V59 commands](../results/echo2-speed.md#reproduce-the-schedules). For the earlier five-model comparison see [training on 10M boards](scaling.md).

1. **Base.** Start three [906,363-weight players](../models/architecture.md) from the same V3 checkpoint, already trained on 655,360 Lichess and 16,384 [Leela examples](https://huggingface.co/datasets/NightWinkle/lc0-kovax-distill/tree/9bb6a10f5863559d892ea9771dfb3a609b34dd88). Shuffle 1,048,576 new positions separately for each seed. Use 4,096 AdamW updates of 256, peak rate 0.0006, 128 warmup steps and gradient clipping at 1. Decay to a tenth of the peak over the final quarter.
2. **Peer.** Freeze the bases. On 262,144 separate boards, teach each player from the other two. Only its new 76,608-weight correction changes. Use 1,024 batches of 256 at peak rate 0.0006.
3. **Tactical.** Restart from each frozen base. Use the first 262,144 training positions to sample 196,608 ordinary examples, 32,768 with safe and unsafe moves and 32,768 with a mate. The last two groups permit repeats. Train the [90,047-weight module](../../src/gep/training/tactics.py) for 2,048 batches of 128 at peak rate 0.0015. Weight positives 25× for mate, 5× for danger and 3× for check. Scale the check loss by 0.35.

[Install the package](../../README.md#run-the-research-code) and [prepare the archives](../datasets/data.md). The [run record](../../benchmarks/results/run.json) lists input hashes. Use Bash or Zsh and a fresh SSD directory. Omitting `--start` gives a different experiment with random initialization.

```sh
D="/path/to/ssd/experiment"
R="$D/runs"
python -m gep.training.train --data "$D"/scale/part{0,1,2,3}.npz \
  --start "$D/v3.safetensors" --seeds 401 503 607 --out "$R"

python -m gep.training.peer --data "$D/peers/unlabeled.npz" \
  --bases "$R"/base-{401,503,607}-q4.safetensors --out "$R/exchange"
```

Reserve 10 GB for the peer cache. Keep the seed order fixed. Only the peer command resumes verified work.

For the optional tactical comparison, simulate each archive separately and calibrate each seed.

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

After calibration, evaluate the frozen player on the test split. Here is seed 401.

```sh
gep-evaluate --base "$R/base-401-q4.safetensors" --peer "$R/exchange/peer-401.safetensors" \
  --data "$D/evaldata/test.npz" --labels "$R/test_masks.npz"
gep-puzzles "$R/base-401-q4.safetensors" "$D/puzzles.csv" --peer "$R/exchange/peer-401.safetensors"
```

Omit the peer argument for the base. For the tactical player use `--dual "$R/dual-401.safetensors" --threshold 3` in its place. All three original seeds failed calibration, so 3 was a diagnostic fallback. Use fresh evaluation data and recalibrate for new experiments.
