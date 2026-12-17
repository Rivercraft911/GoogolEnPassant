# EchoRecall

Can a candidate use the board analysis shared by all moves to predict a better reply? [EchoRecall](../../src/gep/models/echo_recall.py) adds **64 gates** to [EchoWorkspace](echo-workspace.md), for **470,558 trainable parameters**. This leaves 470 whole parameters below the half-Pawn limit.

## How the scorer works

1. Run the four board blocks twice and update the same eight shared slots as EchoWorkspace.
2. Give each legal move two queries that read the 64 squares. Add the other query’s first summary through the existing exchange projection.
3. Use those updated queries to retrieve evidence from eight slots. Subtract the uniform average so a query with no preference among slots contributes zero.
4. Each of the two heads has 32 learned gates. Add the gated evidence to its first summary before the existing move judge. The direct score, workspace score and value estimate retain their original paths.

This adds two small attention maps of eight entries per candidate, one shared projection per endpoint and a normalization. Only the gates are new weights. The scorer uses no game tree. Whether it learns to anticipate the opponent’s move remains an empirical question.

## Compare fairly

```python
from gep.models.echo_recall import EchoRecall

model = EchoRecall.from_workspace(workspace_checkpoint)
model.eval()
intact = model(pieces, aux, moves, legal)
without_second_read = model(pieces, aux, moves, legal, recall=False)
```

The gates start at zero, so both routes match the original checkpoint exactly before training. Use a new optimizer for the wider parameter tree. Compare equal updates and identical board order against both the starting player and a continued EchoWorkspace control. Check ordinary move agreement, cross-entropy, full puzzle lines, 1600+ lines and time per position. An inference switch measures reliance on a pathway. A paired training comparison measures whether adding it helped.

[Back to models](../README.md#models)
