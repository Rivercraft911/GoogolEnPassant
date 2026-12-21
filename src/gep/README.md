# Source guide

The package contains the board representation, models and training primitives.
The [research runners](../../benchmarks/README.md) combine them for specific experiments.
For the local Book study, start with the [training guide](../../docs/training/README.md).

To follow one move, start with [play.py](play.py). It loads a checkpoint and asks [board.py](board.py) to encode the position, list the legal moves and rank them with the model.

| Folder | Where to start |
| --- | --- |
| [models](models/) | [Echo](models/echo.py) scores moves. The [backbone](models/backbone.py) builds square representations. [Pawn](models/baseline.py) is the baseline. |
| [data](data/) | [Prepare positions](data/prepare.py), [cache verified shards](data/prepared.py) or [simulate moves](data/simulate.py). |
| [training](training/) | [Train a single model](training/train.py) or [compare several](training/scale.py). The [update step](training/scale_core.py) defines losses and optimizers. |
| [evaluation](evaluation/) | [Compare moves](evaluation/evaluate.py), [grade complete puzzle lines](evaluation/puzzles.py) or [break down scores by rating](evaluation/puzzle_slices.py). |

The [benchmarks](../../benchmarks/README.md) contain experimental variants and self-play trials. The [tests](../../tests/) follow the same folder names as the code they exercise.

## Updating an existing checkout

Run `python -m pip install -e .` again from the repository root to refresh the command-line tools. The command names and checkpoint format are unchanged. Python imports now reflect the folders. For example, use `from gep.models.echo import EchoModel` and `from gep.models.backbone import count_params`. Run benchmark commands as modules from the checkout root.
