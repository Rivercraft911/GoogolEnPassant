# Inspecting a completed confirmation pair

Run these descriptive checks after the [recipe freeze](rev2-confirmation.md). Keep the same SSD output directory across stages and sizes. Use the original printed contract digest as `PIN`. For example, after the first Blunder pair finishes, run the move check from the checkout.

```sh
export PYTHONPATH="$PWD/src:$PWD" TMPDIR="$PWD/../work/tmp"
W=../work
F="$W/v63/confirmation"
"$W/.venv/bin/python" -B -m benchmarks.reporting.rev2_diagnostics \
  --work "$W" --contract "$F/contract.json" --contract-sha256 "$PIN" \
  --out "$F/diagnostics" --size blunder --seed 6211 \
  --stage quality --workers 2 --reuse-v59
```

Choose a stage according to the available results.

| Stage | Required inputs | Output |
| --- | --- | --- |
| `quality` | Two completed 10M fits | Stockfish grades of the saved candidate and archive decisions and L1-long’s decisions on all 8,192 familiar boards and the subset with at most 12 pieces |
| `single` | Completed primary matches | Original scores pooled and split by policy and random openings, plus a batch-of-one replay of every post-opening decision with both logits for each disagreement |
| `panels` | Completed candidate guardrails | One shared CPU run of L1-long on the same complete puzzle lines and four-piece games, with paired counts of new and lost successes |
| `all` | All three inputs above | Three separate reports |

Reports go under `diagnostics/blunder/6211/`. Change the size and seed together. Omit `--seed` after all three pairs finish to write `SIZE/pooled/`. Pooled reports require completed fleet results. Arrays follow the listed seed order. Bootstrap samples keep all seeds together for a board or opening. The original confirmation games and archive guardrails determine qualification.

**Move grades.** Each independent Stockfish 19 process uses one thread, a 1 MiB hash and a fresh game for each forced root move at 4,096 nodes. The [V59 method](../results/echo2-speed.md#v59-does-replay-help-at-one-million-positions) takes the last unflagged WDL from the mover’s perspective. Expected points range from zero to one. Counts at ±0.05 include equality. The best-of-two estimate uses the judge’s answers and can overstate the gain available to a player. Training overlap with L1-long is unknown.

The default is one worker. Optional `--reuse-v59` checks the original V59 score file’s SHA-256 and reuses matching board and move pairs. Keep that flag consistent when rerunning a report. New scores are cached in SQLite across seeds and sizes. Rerun an interrupted command to resume. A file named `STOP` under the output directory requests a halt at the next check. Allow an active panel evaluation or replay to finish.

## Which long lines and won endings fail?

This descriptive breakdown was added after seeing the first two Book pairs. It cannot affect the frozen test. Use the final grade for one size, including its six verified input digests, and supply the digest from that grade as `GRADE`.

```sh
SIZE=book
"$W/.venv/bin/python" -B -m benchmarks.reporting.rev2_lines \
  --work "$W" --contract "$F/contract.json" --contract-sha256 "$PIN" \
  --grade "$F/report-$SIZE/report.json" --grade-sha256 "$GRADE" \
  --out "$F/lines-$SIZE.json"
```

Count solver decisions in the reference line. There are 3,790 two-decision cases, 3,226 three-decision cases and 1,176 with at least four decisions. Keep failed first moves in the denominator. For each quantity report a mean over all three fits. Resample puzzles with the three pairs together for the comparison of complete lines. Length and difficulty can vary together. A long puzzle can still be solved by recognizing familiar patterns.

For winning four-piece positions, separate knight versus pawn from bishop and pawn versus king. Replay each unconverted win until a move loses the unconditional tablebase win or the rules end the game. Report the first event and the eventual termination separately. Classify the event relative to the first promotion by either side. Syzygy WDL values alone omit reversible moves already on the clock. The recorded game applies draw claims. This helps distinguish a drawn repetition from a move that immediately changed a win to a draw.

## Would a teacher keep the win?

This exploratory test followed the first Book grade. Use the same `GRADE`, `PIN` and `SIZE` as above and the CPU ONNX environment from the [teacher comparison](rev2-teacher.md#reproduction-on-the-external-drive).

```sh
PYTHONPATH="$W/v63/deps:$PYTHONPATH" "$W/.venv/bin/python" -B -m benchmarks.reporting.rev2_endgame_choices \
  --work "$W" --contract "$F/contract.json" --contract-sha256 "$PIN" \
  --grade "$F/report-$SIZE/report.json" --grade-sha256 "$GRADE" \
  --out "$F/choices-$SIZE.json"
```

1. Score each of the 1,024 winning starts once with both teachers. Compare their first moves with the three recorded student choices. Resample starts for a paired estimate of BT4 minus L1-long. The two sizes share these starts.
2. Separately score the first dropped win in each unsuccessful student game when it was the student's turn. Count draws claimed on the defender's turn separately. The same decision can occur in several seeds. These are conditional counts on errors, with no claim of independence or general strength.
3. On each board, check all legal queen-only choices. Immediate mate and automatic draw claims use the recorded history. Otherwise require an unconditional win in Syzygy, which assumes a fresh clock. Compare the greedy move, total probability on winning alternatives and the share of legal moves that win. BT4 uses the FP32 archive adapter, since the starts lack full game histories. Both teachers see the current position without search. This test does not play out their choices.

Only aggregate results are saved. Keep these boards and their decisions out of later training.

## Can the teachers complete the game?

[Results for both teachers](../results/rev2-confirmation.md#can-the-larger-teacher-finish-the-game)

The [teacher match](../../benchmarks/reporting/rev2_teacher_games.py) plays all 2,048 frozen four-piece positions and solves all 8,192 full puzzle lines. It uses the same CPU BT4 export, archive input, queen-only actions and seeded tablebase replies as the student review. Each player gets one greedy move per call. The opponent uses tablebases. This exploratory test uses the same panels as the confirmation check and has no bearing on qualification.

Run the separate `panels` diagnostic for a confirmed size first. Set `REFERENCE` to `l1_sha256` in its verified report. Each BT4 stage checks the data and replays stored blocks of 256 cases. Restarting reuses complete blocks. The grade compares aligned binary outcomes by case, resampling whole puzzles and starting positions. Neither teacher has multiple training seeds here.

```sh
export PYTHONPATH="$W/v63/deps:$PYTHONPATH"
for stage in endgames puzzles
do
  "$W/.venv/bin/python" -B -m benchmarks.reporting.rev2_teacher_games --work "$W" --stage "$stage"
done
"$W/.venv/bin/python" -B -m benchmarks.reporting.rev2_teacher_games \
  --work "$W" --stage grade --reference-sha256 "$REFERENCE"
```
