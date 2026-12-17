# Ten million boards per player

V5 compared five models. V6 added Echo and CompactReply. See the [seven final scores](../results/echo-survival.md#how-the-10m-run-ended).

Can repeated computation help a small chess player compete with Pawn at the same training budget? Each run starts from fresh weights with seed 701. All five players see the same boards in the same order. They take turns on one Apple M4 Pro. A common data budget makes it easier to see which architecture learns more from each board. Speed and parameter count measure other costs.

## The players

| Run | Parameters | How it chooses |
| --- | ---: | --- |
| `compact` | 531,258 | Run four transformer blocks twice, then let eight blank slots reread the board. |
| `pawn` | 942,057 | Use Pawn’s network with the same legal-move training objective as our three players. This is the primary comparison. |
| `workspace` | 944,730 | Eight distinct transformer blocks, followed by the same [blank slots](../models/deliberate.md). |
| `reply` | 906,363 | Ask which squares a reply might start and end on for every candidate. |
| `pawn-full` | 942,057 | Use the same initial Pawn weights, normalize the training policy over all 4,096 square pairs. |

```mermaid
flowchart LR
    B["64 square tokens"] --> C["4 blocks"]
    C -->|"Same weights again"| C
    C --> W["8 scratch slots"]
    B --> L["8 distinct blocks"]
    L --> W
    W -->|"Second read, tied weights"| W
    W --> P["One score per legal move"]
```

Compact uses 43.6% fewer weights than Pawn. It still applies eight blocks, so the reduction in memory for weights does not guarantee faster training. Compare compact with workspace to see the effect of reusing blocks. Turning off one or both workspace reads at evaluation tests how a trained player uses those reads. The network has never been told what any particular slot should represent.

[Pawn’s trainer](https://github.com/d3xvn/pawn/blob/main/train.py) uses all square pairs during training. Both Pawn versions here use our filtered split, canonical legal move encoding, tie handling and maximum recorded value target. This isolates a loss difference on the same examples. It cannot reproduce the original 180M run. All models choose from legal moves at evaluation. Nothing in this phase teaches custom tactics, game results or peer targets.

## First 500k checkpoint

All five arms had completed 489 updates, still inside the learning rate warmup. We scored the same frozen weights on development boards and on the public puzzles as an early diagnostic. We kept the training schedule fixed. The blind board split stays closed until 10M.

| Player | Engine match | Full solves of 10,000 | Harder group of 3,778 |
| --- | ---: | ---: | ---: |
| Reply | 38.86% | 4,102 | 632 |
| Workspace | 39.25% | 3,865 | 615 |
| Compact | 38.28% | 3,507 | 558 |
| Pawn · all moves | 34.71% | 2,537 | 365 |
| Pawn · legal | 35.14% | 2,517 | 376 |

Reply led on complete puzzle lines, while Workspace had the highest engine agreement. Compact solved 970 more puzzles than the stronger of the two early Pawn controls with 43.6% fewer parameters. All five trail the released Pawn trained on 180M positions. The early ranking may change as training progresses. The models differ in both their backbone and their policy head, so we cannot attribute a gain to the workspace alone.

[Checkpoint hashes and full results by rating band](../../benchmarks/results/v5-500k.json)

## How much faster?

Single-device training trials include forward pass, backpropagation and updates. Each used six warmup steps and 24 timed steps on a prior training shard. Data loading and compilation are excluded. The entries below are measurements from short runs. Seed, data hashes and the full timing records are in [v5.json](../../benchmarks/results/v5.json).

| Reply model training | Batch | Boards per second | MLX peak GiB |
| --- | ---: | ---: | ---: |
| AdamW, float32 | 256 | 2,830 | 2.48 |
| AdamW, mixed | 256 | 4,351 | 1.53 |
| Muon + AdamW, mixed | 256 | 4,102 | 1.62 |
| Muon + AdamW, mixed | 512 | 4,214 | 2.31 |
| Muon + AdamW, mixed | 1,024 | 4,262 | 3.66 |
| Muon + AdamW, mixed | 2,048 | 4,221 | 6.52 |

Most of the speedup came from bfloat16 in the blocks and attention templates. At 1,024 the hybrid update was near the highest measured throughput and matched Pawn’s batch size. The 2,048 batch used more memory for little benefit. These trials measure throughput only. They cannot say which optimizer gives a stronger player.

[Muon](https://ml-explore.github.io/mlx/build/html/python/optimizers/_autosummary/mlx.optimizers.Muon.html) updates matrices inside the transformer blocks at peak rate 0.02. AdamW updates everything else at 0.003. Both have zero weight decay. We keep float32 master weights, gradient updates, embeddings and heads. The loss is policy cross-entropy plus 0.5 times the binary cross-entropy for value. The learning rates rise for 500 updates, stay flat to 75% and decay linearly toward zero.

## Data and evaluation

The [Lichess evaluation export](https://database.lichess.org/#evals) supplied 10,000,000 training boards with 19,881,874 move labels. Of these boards, 4,077,937 had more than one labeled move. We screened by depth, nodes and legal moves as described in the [data guide](../datasets/data.md). We started with the unscanned tail of the previous source permutation and continued through shuffled windows of 65,536 new records. No model chose which examples to accept.

The build blocked 2,893,386 earlier position families and separate symmetric endgame exercises. A second pass reconstructed all 10,065,536 selected records from source, including both 32,768-board evaluation splits. It found no overlap under the family key. Related openings can still recur. The local SSD retains the source, selection scripts and full replay manifests. The repository contains summary hashes only.

At 0.5M, 1M, 2M and 5M positions, compare engine agreement and policy cross-entropy on development boards. At 10M, score the separate blind boards and rescore all 10,000 public puzzle lines, including workspace comparisons at zero, one and two reads. The model picks its highest-rated legal move. An entire line must be correct. A checkmating alternative also counts at the end. Only queen promotions are available. [Scoring details](../../benchmarks/results/v4.md#reading-the-numbers)

### What would 95% take?

| Group | Released Pawn | Target |
| --- | ---: | ---: |
| All 10,000 puzzles | 7,464 | 9,500 |
| 3,778 puzzles in bands below 70% | 1,812 | 3,590 |

The second group combines rating bands 1600–1999, 2000–2399, 2400–2799 and 2800+. They each had under 70% full solves with the released model. There are only four puzzles in the last band. We report how often each model fixes one of Pawn’s 2,536 misses and how often it loses one of its correct solutions. Reaching 95% overall requires a net gain of 2,036.

The published model trained on [180M positions](https://huggingface.co/d3xvn/pawn). Each new player gets one eighteenth of that volume. This experiment can measure relative performance at 10M. It cannot establish a ceiling at 180M or an Elo rating. One shared seed does not estimate variation across independent training runs.

## Run on an SSD

Install the package as in the [quick start](../../README.md). Set `D` to the experiment directory. Prepare `data/part00.npz` through `data/part19.npz`, plus `data/dev.npz` and `data/blind.npz`. Every archive needs a matching JSON file containing `rows` and `sha256`. The [converter](../datasets/data.md) can prepare new data. For new splits, explicitly exclude all earlier boards when converting. After checking the records, create the completion markers using the function below.

```python
import hashlib
import json
from pathlib import Path
import numpy as np

def mark_ready(path: Path):
    with np.load(path, allow_pickle=False) as data:
        rows = len(data["count"])
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with path.with_suffix(".json").open("x") as output:
        json.dump({"rows": rows, "sha256": digest}, output)
```

The historical exclusion lists are required to rebuild the exact split.

```sh
D="/path/to/ssd/experiment"
gep-scale --data "$D/data" --out "$D/runs" --puzzles "$D/../data/puzzles.csv" \
  --reference "$D/ref/released.csv" --batch 1024 --seed 701 --warmup 500
```

The optional reference file has columns `PuzzleId,solved` and a binary value for each unique [public puzzle](https://storage.googleapis.com/searchless_chess/data/puzzles.csv). Omit `--reference` to skip the comparison against the released model. For a training-only trial, use fresh output, small equal-sized shards, `--rows`, `--shards` and `--no-eval`.

Each 500,000-row shard takes 488 full updates and one short batch of 288. The 65,536-row initial checkpoint adds no extra step. This gives 9,780 updates per player. Every checkpoint saves float32 inference weights and records a hash of the current optimizer snapshot. Re-run the same command after an interruption. The runner checks saved states and shard hashes and resumes each player at its latest complete checkpoint. The lock blocks a second writer. A partial segment repeats after a hard stop.

Read `runs/latest.json` or use the five-player viewer. To refresh the HTML periodically, add `--watch-pid` with the training process ID. It exits when training ends.

```sh
python -m benchmarks.reporting.monitor "$D/runs" "$D/status.html"
gep-play --arch compact --base "$D/runs/compact/model-500000.safetensors" --rounds 2
```

Final metrics go into `runs/blind-10000000.json`. Until that file exists, a puzzle target is a goal and training loss is only a diagnostic.

[Back to training](../README.md#training)
