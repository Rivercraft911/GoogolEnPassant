# Model versions

An experiment number records a question. A model version identifies weights that someone can load. Several experiments can inform one release. We keep a failed trial in the record even when we discard its weights.

## First family

[Version **1.0.0**](../results/v27-scale.md) includes Blunder trained on 61M positions, Book on 30M and Holy Hell on 1M. All three use the [Echo design selected in V27](../training/model-family.md). Holy Hell's short run measures early learning.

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
| [V31](../results/refinements.md) | Do the two teachers need different designs? | Two training seeds, two architectures, or both |
| [V32](../results/refinements.md) | Can a player learn from four moves and choose between two? | One shared network with two or four training candidates |
| [V33](../results/refinements.md) | Can the first pass learn to imitate the second? | Frozen Echo with identical small updates trained on different targets |
| [V34](../results/refinements.md) | Does blending other game results with a draw improve an update? | Replay the same self-play games with several credit estimates |
| [V35](../results/refinements.md) | Did the four-move correction generalize? | The frozen rule on 4,096 new positions |
| [V36](../results/hybrid.md) | Can L1-long teach Echo and Streams? | Archive update and teacher blend on the same frozen parents |
| [V37](../results/hybrid.md) | Can we afford 14 layers below half of Pawn’s size? | Independent and repeated blocks, with and without a memory trace |
| [V38](../results/hybrid.md) | Which combination works from scratch? | Three architectures and two training targets |
| [V39](../results/hybrid.md) | Does the teacher advantage persist? | Echo with archive or blended targets, three fresh paired seeds at 65,536 boards |
| [V40](../results/teachers.md) | Are two designs more useful than two seeds? | Six pairs per group and all eight three-seed votes |
| [V41](../results/teachers.md) | What does L1-long know about moves without engine labels? | Rank the proposals of sixteen players on a fixed development panel |
| [V42](../results/teachers.md) | Do the V39 students play better moves? | Forced moves on a second panel and rankings on V41 proposals |
| [V43](../results/teachers.md) | How far should we follow a move to teach a student? | Two plies, eight plies and full outcomes against a different rival |
| [V44](../datasets/quality.md) | How much overlap is in 200M training positions? | Stricter placements, material checks and legal replay |
| [V45](../datasets/quality.md) | Can we reserve fresh quiet and defensive puzzles? | 8,192 separate games in four rating bands |
| [V46](../datasets/quality.md) | Can Echo preserve a win or draw? | All legal outcomes on 59,087 four-piece positions |
| [V47](../training/model-family.md#v47-what-fits-in-half-an-hour) | How much does width buy? | The three sizes at fixed examples and fixed training time |
| [V48](../results/blunder-10m.md) | Where did Blunder improve from 5M to 10M? | First moves, later decisions, training overlap and 768 games |
| [V49](../datasets/quality.md#v49-can-echo-keep-the-win-after-a-good-start) | Can Echo keep a win after a good start? | Six turns with two tablebase reply orders and a check for shared positions |
| [V50](../results/blunder-61m.md) | Would choosing perfectly between two moves be enough? | Blunder at 10M and 61M, ranked moves on 10,000 puzzles and 768 paired games |
| [V51](../training/model-family.md#v51-does-book-catch-up-in-two-hours) | Does the smaller player keep its early advantage? | Book and Blunder at six training budgets from 30 to 120 minutes |
| [V52](../results/echo2.md) | Does it help to compare all legal moves? | Echo and two ways of weighting rivals, trained on the same teacher targets |
| [V53](../results/echo2.md) | Can we stabilize the comparison? | Centered move features and a check with the comparison disabled |
| [V54](../results/echo2.md) | Does the improvement hold on fresh seeds? | Echo and centered Echo 2 on three new seeds with engine grading |
| [V55](../results/echo2-speed.md) | Can we label boards faster? | L1-long on CPU and GPU against 65,536 saved targets |
| [V56](../results/echo2-speed.md) | Can we delay the second board pass? | Five batch and depth schedules on three seeds |
| [V57](../results/echo2-speed.md) | Can a frozen Blunder learn the new comparison? | Six updates to just the move comparison using cached features |
| [V58](../results/echo2-speed.md) | Can we fit more practice in the same time? | Staged depth with replay against full depth on three new seeds |
| [V59](../results/echo2-speed.md#v59-does-replay-help-at-one-million-positions) | Does replay hold up at one million positions? | Three pairs, 8,192 separate boards and 384 games. Full depth had lower loss on every seed. |

These follow-up trials leave the V27 selection rules unchanged.

## Try a checkpoint

Keep the weights and their matching JSON record together. From the checkout with the [package installed](../../README.md#try-echo), run the following command on Apple silicon.

```sh
python -m benchmarks.evaluation.family_play /path/to/blunder.safetensors --top 3
```

Add `--fen` and a quoted position to try another board. The loader checks the weights against the recorded digest, parameter count and inference policy. Two models can use identical weight shapes and still read the board a different number of times. The player ranks legal moves directly and always promotes to a queen.
