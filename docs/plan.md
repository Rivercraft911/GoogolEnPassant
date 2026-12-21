# V24 and V25 · How a move changes the opponent’s reply

This is the historical move-edit study. See the [current training plan](training/v65.md) and [project guide](README.md) for the active work.

[The V25 pilot](results/move-edits.md) tested two changes to the 10M Echo. One showed the model which squares changed. The other taught it which opponent reply became dangerous. Neither beat the ordinary training update. We stopped after the pilot.

## Example

[White to move](https://lichess.org/analysis/standard/6k1/1b3p2/pp4q1/8/P7/4Q1KP/1P2p1P1/R3R3_w_-_-_0_1). Echo assigned 60.7% to Kh2, allowing Qxg2#. Its fourth choice, Kh4, received 7.6%. Against Kh4, Black should prefer Qh7+ to Qxg2.

| White move | White’s expected points after Qxg2 | After Qh7 |
| --- | ---: | ---: |
| Kh2 | 0.00 (mate) | 1.00 |
| Kh4 | 1.00 | 0.50 (check) |

The values are fixed-budget engine estimates. Only checkmate is conclusive.

## V24 measurements

On [1,308 confidently misranked positions](../benchmarks/results/v24-replies.json), the engine favored a recorded alternative by at least 0.05 expected points. Echo ranked that move outside its top two 997 times and outside its top eight 154 times. A selector limited to two moves cannot recover those 997 alternatives.

In 626 cases the engine chose different replies and both replies were legal after either move. We scored all four continuations at 16,384 nodes each. On 318 boards, each reply was better by at least 0.05 in its own branch. This also happened on 303 of 755 boards where the engine supported Echo’s choice. Changing replies alone is a weak error detector.

After excluding 46 positions that overlapped earlier training or teacher data, the counts were 314 of 613 and 292 of 722. V25 used separate development panels.

## V25 implementation

For each affected square, subtract its old embedding from its new one. Include castling, captures, en passant and promotion. Use the first attention map to weight the changes and project them from 96 channels to 8 to 32. This adds 1,024 weights, bringing [EditedEcho](../benchmarks/models/edited_echo.py) to 470,166.

The reply loss compared the two replies across both candidate moves. Ordinary policy training still covered all legal moves. Across 39 runs on 8,192 boards, the combined change gained 78 puzzle solves compared with 79.7 for ordinary training. [Results and controls](results/move-edits.md)
