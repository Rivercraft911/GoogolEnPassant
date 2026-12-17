# Echo with an eight-slot workspace

**470,494 trainable parameters.** This leaves 534 below the integer half-size limit of 471,028. The [model](../../src/gep/models/echo_workspace.py) asks whether a shared board calculation can improve [Echo](echo.md) while retaining its move-specific scorer.

At [2M positions](../results/at-2m.md), removing Echo’s second pass through the four shared board blocks cost 2,647 top moves on development boards. Cutting the move scorer to a single read gained six top moves and lost 23 complete puzzle lines. Those results suggest keeping the repeated blocks and testing a different use for the extra read. They do not establish the cause of Pawn’s catch-up.

## One board, two ways to score moves

1. **Board** · Run the same four 96-channel blocks twice. Keep Echo’s small value head and its direct source and destination score.
2. **Per move** · Echo’s two queries read the board once. The move scorer adds its correction.
3. **Per board** · Eight learned slots each hold two 32-channel vectors. In each of two rounds they read the 64 squares and all eight slots. The two halves exchange their results through Echo’s existing projection.
4. **Combine** · Each slot produces a source map and a destination map. Multiply the maps at each candidate’s endpoints, weight each product by its learned gain and sum over slots. This gives the [workspace](deliberate.md) a correction of rank at most eight. Only the requested entries are computed. The model adds that score to the other two and masks illegal moves.

The workspace shares Echo’s square keys, square values and direct endpoint embeddings. It reuses one projection for the slot keys and final probes. The third output gives the two candidate attention maps over squares. There is no game-tree search or extra teacher label.

| Change from Echo | Parameters |
| --- | ---: |
| Original Echo | 469,142 |
| Four more 64-channel slots | +256 |
| Two 32-channel RMS normalizations | +64 |
| One 32 × 32 shared projection | +1,024 |
| Eight learned gains | +8 |
| **EchoWorkspace** | **470,494** |

## Make the trade-off measurable

Use the same board order, seed and learning schedule for each architecture. Compare development policy loss and top-move agreement, puzzle solutions, color-swapped games and positions per second. Repeating the model with a fresh seed matters more than a close early ranking.

For a frozen checkpoint, set `rounds` to 0, 1 or 2 to bypass the workspace, run it once or run both updates. At initialization, zero rounds exactly matches one-read Echo with the same seed. On trained weights, these switches test reliance on the workspace. Set `move_read=False` when calling the model to retain the workspace and disable the move-specific correction. Set `refine=False` to remove both corrections. The value estimate stays the same in all cases.

[Back to models](../README.md#models)
