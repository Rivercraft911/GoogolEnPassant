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
