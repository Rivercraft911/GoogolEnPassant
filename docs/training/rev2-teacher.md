# Can a larger policy teach more than L1-long?

The [completed comparison](../results/rev2-teacher.md) includes the original decision and a deeper recheck.

Start with one decision from each of 2,048 fresh standard games. Fix the evaluation before using either policy to label student training data. This is a comparison of moves, not a strength rating.

## What the teacher sees

Use [Leela BT4-it332](https://lczero.org/play/networks/bestnets/), the 15-block network with a 1,024-wide embedding. Its file declares the classic 112-plane input. Export its vanilla policy with [Lc0 v0.32.1](https://github.com/LeelaChessZero/lc0/tree/v0.32.1). Supply only legal moves in the student's order. Both teachers choose a move from one evaluation with no search.

The [adapter](../../benchmarks/data/rev2_bt4.py) follows the [upstream input planes and policy order](https://github.com/LeelaChessZero/lc0/blob/v0.32.1/src/neural/encoder.cc). Its move table is built from square geometry and checked against the digest of all 1,858 move names. Castling uses the rook square. The student keeps only queen promotions. The archive filters immediate promotions.

* **Primary.** Give BT4 only the board, castling flags and en passant file available to the student. Treat the mover as White, set the halfmove clock to zero and omit repetitions. Use the standalone FEN history convention. Repeat the board in missing frames unless it is the starting position. Undo a known double pawn push in the missing frames.
* **Diagnostic.** Give BT4 the actual side, clock, repetitions and up to seven previous boards from the game. Compare it on the same positions. This answers whether we need a different data source.

## Decision before relabeling

Use [seed 630189](../../benchmarks/data/rev2_teacher_panel.py) and the existing Blunder self-play sampler. One half of the decisions have at most twelve pieces. The other half have more. Exclude protected placements, previous paired examples, the development openings and training matches under reflection or color reversal. Keep distinct ten-ply branches. Reject immediate promotions as in the archive. Neither teacher generates these games.

Judge each distinct move after playing it on the original game history. Score terminal moves exactly. Otherwise use the pinned Stockfish 19 binary, one thread, 1 MiB hash, cleared state, no tablebases and 4,096 requested nodes per child. Use its win, draw and loss estimate in the original mover's frame. Maintain a single evaluation for each shared choice.

Use the mean paired difference in expected points across all games, counting ties on agreements. Draw 20,000 bootstrap samples of games within the two material groups. Report disagreements separately. Advance the archive input only if the lower two-sided 95% endpoint exceeds zero and the late-game point estimate is no worse than one percentage point below L1. Full history cannot qualify the archive. A positive result justifies a matched student test on 5M positions. Check for gains over L1-distilled Echo and transfer to an independent rival before expanding the cache.

## Reproduction on the external drive

Use the local SSD layout and the environment described in the [sprint notes](rev2-sprint.md). The teacher environment adds ONNX Runtime 1.23.2. The [network file](https://storage.lczero.org/files/networks-contrib/BT4-1024x15x32h-swa-6147500-policytune-332.pb.gz) has SHA-256 `e6ada9d6c4a769bfab3aa0848d82caeb809aa45f83e6c605fc58a31d21bdd618`. The adapter pins both ONNX exports. Recheck parity before accepting a different converter or precision.

```sh
export PYTHONPATH="$PWD/../work/v63/deps:$PWD/src:$PWD"
W=../work
V=$W/v63
P=$W/.venv/bin/python
for dtype in f32 f16
do
    "$V/bt4/source/build/lc0" leela2onnx --input="$V/bt4/bt4-it332.pb.gz" \
        --output="$V/bt4/bt4-$dtype.onnx" --onnx-data-type="$dtype" \
        --policy-head=vanilla --value-head=winner
done
"$P" -B -m benchmarks.data.rev2_teacher_panel --work "$W" --out "$V/panel" \
    --parent ../releases/v1.0.0/blunder.safetensors
"$P" -B -m benchmarks.evaluation.rev2_teacher --panel "$V/panel/panel.json" \
    --weights "$V/bt4/bt4-f32.onnx" --l1 "$W/v23/kilroy/weights.safetensors" \
    --engine "$W/v18/teacher/stockfish/stockfish-macos-universal" \
    --out "$V/gate" --stop "$V/control/STOP"
```

The [evaluator](../../benchmarks/evaluation/rev2_teacher.py) pins the panel, verifies the full histories and saves each completed block of 32 games. The sources are self-play games. The interval reflects these sampled positions and this judge. It omits systematic errors shared by the teachers or the judge.
