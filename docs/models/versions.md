# Model versions

An experiment number records a question. A model version identifies weights that someone can load. Several experiments can inform one release. We keep a failed trial in the record even when we discard its weights.

## First family

We reserve **1.0.0** for the first verified family from [V27](../training/model-family.md). Blunder gets the longest run. Book tests the chosen design with more channels. Holy Hell gets a short training run, so its score only measures early learning.

Each model has its own name, version, training seed, number of positions and SHA-256 digest. A change to the architecture or inference procedure increments the first number. New training or post-training on the same design increments the second. A corrected description or packaging change with identical weights increments the third. Model versions are independent of the Python package version.

Intermediate checkpoints use the experiment, variant, seed and number of positions. For example, `V27 / Blunder Staged / 2701 / 1M` means one million training examples. It describes one trial, before any release decision.

## Experiment index

| Trial | Question | Comparison |
| --- | --- | --- |
| [V26](../results/scale-screen.md) | What does another pass buy early in training? | Short runs on 65,536 positions |
| [V27](../training/model-family.md) | Which of five small designs earns a long run? | Three seeds at 1M, two for the finalists at 5M, then a test at three sizes |
| [V28](../results/refinements.md) | Can competition between legal moves reveal when the second choice is better? | Teacher scores with and without the information from neighboring moves |
| [V29](../results/refinements.md) | Can Echo learn how much of the second pass to keep? | A small learned correction and a control with the same number of weights |
| [V30](../results/refinements.md) | Can we separate surprising self-play outcomes from sampling noise? | Fit on one set of games and measure variance on another |
| V31 | Do the two teachers need different designs? | Two training seeds, two architectures, or both |
| V32 | Can a player learn from four moves and choose between two? | One shared network with two or four training candidates |
| V33 | Can the first pass learn to imitate the second? | Frozen Echo with identical small updates trained on different targets |
| V34 | Does blending other game results with a draw improve an update? | Replay the same self-play games with several credit estimates |

V28 through V34 reuse archived records or the V27 checkpoints. Their results can motivate a new trial. They do not change the V27 selection rules.

## Try a checkpoint

Keep the weights and their matching JSON record together. From the checkout with the [package installed](../../README.md#try-echo), run the following command on Apple silicon.

```sh
python -m benchmarks.evaluation.family_play /path/to/blunder.safetensors --top 3
```

Add `--fen` and a quoted position to try another board. The loader checks the weights against the recorded digest, parameter count and inference policy. Two models can use identical weight shapes and still read the board a different number of times. The player ranks legal moves directly and always promotes to a queen.
